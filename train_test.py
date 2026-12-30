import os
import random
import json, torch
import numpy as np
import torch.backends.cudnn
import torch.utils.data
import scipy.sparse as sp
from mpl_toolkits.axes_grid1 import make_axes_locatable
from model import (
    Predictor, PairAwarePredictor, CrossAttentionPredictor,
    GIMFPredictor, GIMFv2Predictor, GIMFv21Predictor,
    GIMFv22Predictor, GIMFv23Predictor, GIMFv24Predictor,
    GIMFv3Predictor, MFCLDTA
)
from metrics import model_evaluate
from torch_geometric import data as DATA
from utils import (
    argparser, DTADataset, GraphDataset, ProteinGeometryDataset, collate,
    predicting, read_data, train, setup_seed, sparse_mx_to_torch_sparse_tensor,
    minMaxNormalize, denseAffinityRefine, get_dynamic_cl_params
)
from Drug3DInput import load_or_create_drug_3d_graph
import warnings
import hashlib
from result_io import save_result

warnings.filterwarnings('ignore')

def _build_dta_dataset(affinity_mat, rows, cols, indices):
    selected_rows = rows[indices]
    selected_cols = cols[indices]
    selected_y = affinity_mat[selected_rows, selected_cols]
    dataset = DTADataset(
        drug_ids=selected_rows,
        target_ids=selected_cols,
        y=selected_y
    )
    return dataset, selected_rows, selected_cols, selected_y


def _observed_pairs_digest(rows, cols):
    pairs = np.stack((rows, cols), axis=1).astype(np.int64, copy=False)
    return hashlib.sha256(pairs.tobytes()).hexdigest()


def _partition_entities(entities, seed, validation_fraction, test_fraction):
    entities = np.unique(entities).astype(np.int64)
    if len(entities) < 3:
        raise ValueError('Cold splitting requires at least three unique entities')
    if not 0 < validation_fraction < 1:
        raise ValueError('cold_validation_fraction must be in (0, 1)')
    if not 0 < test_fraction < 1:
        raise ValueError('cold_test_fraction must be in (0, 1)')
    if validation_fraction + test_fraction >= 1:
        raise ValueError(
            'cold validation and test fractions must sum to less than 1'
        )

    shuffled = entities.copy()
    np.random.RandomState(seed).shuffle(shuffled)
    validation_count = max(1, int(round(len(shuffled) * validation_fraction)))
    test_count = max(1, int(round(len(shuffled) * test_fraction)))
    if validation_count + test_count >= len(shuffled):
        raise ValueError('Cold split leaves no training entities')

    test_entities = np.sort(shuffled[:test_count])
    validation_entities = np.sort(
        shuffled[test_count:test_count + validation_count]
    )
    train_entities = np.sort(shuffled[test_count + validation_count:])
    return train_entities, validation_entities, test_entities


def _cold_partition_indices(rows, cols, split_mode, seed,
                            validation_fraction, test_fraction):
    if split_mode == 'cold_both':
        drug_partitions = _partition_entities(
            rows, seed, validation_fraction, test_fraction
        )
        target_partitions = _partition_entities(
            cols, seed + 1000003, validation_fraction, test_fraction
        )
        names = ('train', 'validation', 'test')
        partition = {}
        for index, name in enumerate(names):
            drug_entities = drug_partitions[index]
            target_entities = target_partitions[index]
            partition[f'{name}_drug_entities'] = drug_entities
            partition[f'{name}_target_entities'] = target_entities
            partition[f'{name}_index'] = np.flatnonzero(
                np.isin(rows, drug_entities)
                & np.isin(cols, target_entities)
            )
        return partition

    if split_mode == 'cold_drug':
        pair_entities = rows
    elif split_mode == 'cold_target':
        pair_entities = cols
    else:
        raise ValueError(f'Unsupported cold split mode: {split_mode}')

    train_entities, validation_entities, test_entities = _partition_entities(
        pair_entities, seed, validation_fraction, test_fraction
    )

    train_index = np.flatnonzero(np.isin(pair_entities, train_entities))
    validation_index = np.flatnonzero(
        np.isin(pair_entities, validation_entities)
    )
    test_index = np.flatnonzero(np.isin(pair_entities, test_entities))
    return {
        'train_entities': train_entities,
        'validation_entities': validation_entities,
        'test_entities': test_entities,
        'train_index': train_index,
        'validation_index': validation_index,
        'test_index': test_index,
    }


def _entity_overlaps(train_entities, validation_entities, test_entities):
    return {
        'train_validation': len(train_entities & validation_entities),
        'train_test': len(train_entities & test_entities),
        'validation_test': len(validation_entities & test_entities),
    }


def _validate_cold_partition(partition, rows, cols, split_mode):
    if split_mode == 'cold_both':
        drug_sets = [
            set(map(int, partition[f'{name}_drug_entities']))
            for name in ('train', 'validation', 'test')
        ]
        target_sets = [
            set(map(int, partition[f'{name}_target_entities']))
            for name in ('train', 'validation', 'test')
        ]
        drug_overlaps = _entity_overlaps(*drug_sets)
        target_overlaps = _entity_overlaps(*target_sets)
        if any(drug_overlaps.values()) or any(target_overlaps.values()):
            raise ValueError(
                'Cold-both entity leakage detected: '
                f'drugs={drug_overlaps}, targets={target_overlaps}'
            )
    else:
        entity_key = 'drug' if split_mode == 'cold_drug' else 'target'
        train_entities = set(map(int, partition['train_entities']))
        validation_entities = set(map(int, partition['validation_entities']))
        test_entities = set(map(int, partition['test_entities']))
        overlaps = _entity_overlaps(
            train_entities, validation_entities, test_entities
        )
        if any(overlaps.values()):
            raise ValueError(f'Cold split entity leakage detected: {overlaps}')

    index_sets = [
        set(map(int, partition['train_index'])),
        set(map(int, partition['validation_index'])),
        set(map(int, partition['test_index'])),
    ]
    if ((index_sets[0] & index_sets[1]) or (index_sets[0] & index_sets[2])
            or (index_sets[1] & index_sets[2])):
        raise ValueError('Cold split pair indices overlap')
    if (split_mode != 'cold_both'
            and set.union(*index_sets) != set(range(len(rows)))):
        raise ValueError('Cold split does not partition every observed pair')
    if any(len(values) == 0 for values in index_sets):
        raise ValueError('Cold split produced an empty sample partition')

    if split_mode == 'cold_both':
        names = ('train', 'validation', 'test')
        for index, name in enumerate(names):
            selected = np.fromiter(index_sets[index], dtype=np.int64)
            if not (
                set(map(int, rows[selected])).issubset(drug_sets[index])
                and set(map(int, cols[selected])).issubset(target_sets[index])
            ):
                raise ValueError(
                    f'Cold-both {name} samples violate entity assignment'
                )
            expected_indices = set(map(int, np.flatnonzero(
                np.isin(rows, list(drug_sets[index]))
                & np.isin(cols, list(target_sets[index]))
            )))
            if index_sets[index] != expected_indices:
                raise ValueError(
                    f'Cold-both {name} samples do not match its entity block'
                )
        retained = len(set.union(*index_sets))
        print('Cold entity type: drug+target')
        print(
            'Cold drug counts train/validation/test:',
            *(len(values) for values in drug_sets)
        )
        print(
            'Cold target counts train/validation/test:',
            *(len(values) for values in target_sets)
        )
        print('Cold drug overlap audit:', drug_overlaps)
        print('Cold target overlap audit:', target_overlaps)
        print('Cold-both excluded cross-partition pairs:', len(rows) - retained)
    else:
        print(f'Cold entity type: {entity_key}')
        print(
            'Cold entity counts train/validation/test:',
            len(train_entities), len(validation_entities), len(test_entities)
        )
    print(
        'Cold sample counts train/validation/test:',
        len(index_sets[0]), len(index_sets[1]), len(index_sets[2])
    )
    if split_mode != 'cold_both':
        print('Cold entity overlap audit:', overlaps)
    print('COLD SPLIT LEAKAGE AUDIT: PASSED')


def _cold_split_indices(affinity_mat, rows, cols, dataset, protocol,
                        split_mode, seed, validation_fraction,
                        test_fraction, manifest_path):
    if protocol not in ('validation', 'selected_test'):
        raise ValueError(
            'Cold splits support only validation and selected_test protocols'
        )
    if not manifest_path:
        raise ValueError('Cold split mode requires --cold_split_path')

    digest = _observed_pairs_digest(rows, cols)
    if os.path.exists(manifest_path):
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        expected = {
            'dataset': dataset,
            'split_mode': split_mode,
            'seed': int(seed),
            'affinity_shape': list(affinity_mat.shape),
            'observed_pair_count': int(len(rows)),
            'observed_pairs_sha256': digest,
        }
        for key, expected_value in expected.items():
            if manifest.get(key) != expected_value:
                raise ValueError(
                    f'Cold split manifest {key} mismatch: '
                    f'{manifest.get(key)!r} != {expected_value!r}'
                )
        entity_names = (
            (
                'train_drug_entities', 'validation_drug_entities',
                'test_drug_entities', 'train_target_entities',
                'validation_target_entities', 'test_target_entities'
            )
            if split_mode == 'cold_both'
            else ('train_entities', 'validation_entities', 'test_entities')
        )
        partition = {
            name: np.asarray(manifest[name], dtype=np.int64)
            for name in entity_names
            + ('train_index', 'validation_index', 'test_index')
        }
        print('Loaded frozen cold split manifest:', manifest_path)
    else:
        if protocol == 'selected_test':
            raise FileNotFoundError(
                'selected_test refuses to generate a new cold split: '
                f'{manifest_path}'
            )
        partition = _cold_partition_indices(
            rows, cols, split_mode, seed,
            validation_fraction, test_fraction
        )
        manifest = {
            'format_version': 2 if split_mode == 'cold_both' else 1,
            'dataset': dataset,
            'split_mode': split_mode,
            'seed': int(seed),
            'validation_fraction': float(validation_fraction),
            'test_fraction': float(test_fraction),
            'affinity_shape': list(affinity_mat.shape),
            'observed_pair_count': int(len(rows)),
            'observed_pairs_sha256': digest,
        }
        for name, values in partition.items():
            manifest[name] = [int(value) for value in values]
        manifest['sample_counts'] = {
            'train': len(manifest['train_index']),
            'validation': len(manifest['validation_index']),
            'test': len(manifest['test_index']),
        }
        manifest['excluded_pair_count'] = int(
            len(rows) - sum(manifest['sample_counts'].values())
        )
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
        with open(manifest_path, 'w') as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        print('Created and froze cold split manifest:', manifest_path)

    _validate_cold_partition(partition, rows, cols, split_mode)
    return (
        partition['train_index'],
        partition['validation_index'],
        partition['test_index'],
    )


def process_data(affinity_mat, dataset, num_pos, pos_threshold,
                 protocol='legacy', validation_fold=0,
                 split_mode='standard', split_seed=2,
                 cold_validation_fraction=1.0 / 6.0,
                 cold_test_fraction=1.0 / 6.0,
                 cold_split_path=''):
    dataset_path = 'data/' + dataset + '/'

    rows, cols = np.where(np.isnan(affinity_mat) == False)
    if split_mode != 'standard':
        train_index, validation_index, test_index = _cold_split_indices(
            affinity_mat, rows, cols, dataset, protocol, split_mode,
            split_seed, cold_validation_fraction, cold_test_fraction,
            cold_split_path
        )
        selection_index = (
            validation_index if protocol == 'validation' else None
        )
    else:
        train_folds = json.load(open(dataset_path + 'train_set.txt'))
        test_index = json.load(open(dataset_path + 'test_set.txt'))

        if protocol in ('validation', 'selected_test'):
            if not 0 <= validation_fold < len(train_folds):
                raise ValueError(
                    f'validation_fold must be between 0 and '
                    f'{len(train_folds) - 1}'
                )
            train_index = []
            for fold_index, fold_values in enumerate(train_folds):
                if fold_index != validation_fold:
                    train_index += fold_values
            selection_index = (
                train_folds[validation_fold]
                if protocol == 'validation' else None
            )
        else:
            train_index = []
            for fold_values in train_folds:
                train_index += fold_values
            selection_index = test_index if protocol == 'legacy' else None

    train_dataset, train_rows, train_cols, train_Y = _build_dta_dataset(
        affinity_mat, rows, cols, train_index
    )
    selection_dataset = None
    if selection_index is not None:
        selection_dataset = _build_dta_dataset(
            affinity_mat, rows, cols, selection_index
        )[0]
    test_dataset = _build_dta_dataset(
        affinity_mat, rows, cols, test_index
    )[0]

    train_affinity_mat = np.zeros_like(affinity_mat)
    train_affinity_mat[train_rows, train_cols] = train_Y
    affinity_graph, drug_pos, target_pos = get_affinity_graph(dataset, train_affinity_mat, num_pos, pos_threshold)
    return (train_dataset, selection_dataset, test_dataset,
            affinity_graph, drug_pos, target_pos)


def target2_status(result, targets):
    target_mse, target_ci, target_rm2 = targets
    mse, ci, rm2 = result[:3]
    passed = (
        int(mse < target_mse)
        + int(ci > target_ci)
        + int(rm2 > target_rm2)
    )
    closeness = (
        min(target_mse / max(float(mse), 1e-8), 1.0)
        + min(float(ci) / target_ci, 1.0)
        + min(float(rm2) / target_rm2, 1.0)
    ) / 3.0
    return passed, closeness


def print_target2_status(result, targets):
    target_mse, target_ci, target_rm2 = targets
    passed, closeness = target2_status(result, targets)
    print(
        'Absolute target status: '
        f'MSE={"PASS" if result[0] < target_mse else "FAIL"} '
        f'CI={"PASS" if result[1] > target_ci else "FAIL"} '
        f'RM2={"PASS" if result[2] > target_rm2 else "FAIL"} '
        f'passed={passed}/3 target_score={closeness:.6f}'
    )
    return passed


def validation_result_is_better(result, best_result, metric, min_delta=0.0,
                                targets=(0.140, 0.918, 0.808)):
    if best_result is None:
        return True
    if metric == 'target2':
        result_passed, result_score = target2_status(result, targets)
        best_passed, best_score = target2_status(best_result, targets)
        if result_passed != best_passed:
            return result_passed > best_passed
        return result_score > best_score + min_delta
    metric_index = {'mse': 0, 'ci': 1, 'rm2': 2}[metric]
    if metric == 'mse':
        return result[metric_index] < best_result[metric_index] - min_delta
    return result[metric_index] > best_result[metric_index] + min_delta


def checkpoint_pair_paths(dataset, stage, model_name, suffix):
    architecture_path = (
        f'models/architecture/{dataset}/formal_longrun/{stage}/'
        f'{model_name}_{suffix}.pt'
    )
    predictor_path = (
        f'models/predictor/{dataset}/formal_longrun/{stage}/'
        f'{model_name}_{suffix}.pt'
    )
    return architecture_path, predictor_path


def save_checkpoint_pair(architecture, predictor, paths):
    architecture_path, predictor_path = paths
    os.makedirs(os.path.dirname(architecture_path), exist_ok=True)
    os.makedirs(os.path.dirname(predictor_path), exist_ok=True)
    torch.save(
        architecture.state_dict(), architecture_path,
        _use_new_zipfile_serialization=False
    )
    torch.save(
        predictor.state_dict(), predictor_path,
        _use_new_zipfile_serialization=False
    )


def capture_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state()
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state.get('cuda') is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def save_training_state(path, architecture, predictor, epoch,
                        metadata, progress=None, optimizer=None):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary_path = path + '.tmp'
    payload = {
        'format_version': 1,
        'completed_epoch': int(epoch),
        'architecture': architecture.state_dict(),
        'predictor': predictor.state_dict(),
        'rng_state': capture_rng_state(),
        'metadata': metadata,
        'progress': progress or {}
    }
    if optimizer is not None:
        payload['optimizer_state'] = optimizer.state_dict()
    torch.save(
        payload, temporary_path,
        _use_new_zipfile_serialization=False
    )
    os.replace(temporary_path, path)


def checkpoint_is_due(epoch, final_epoch, interval):
    return interval > 0 and (epoch % interval == 0 or epoch == final_epoch)


def validate_resume_metadata(saved, expected):
    for key, expected_value in expected.items():
        if saved.get(key) != expected_value:
            raise ValueError(
                f'Resume state {key} mismatch: '
                f'{saved.get(key)!r} != {expected_value!r}'
            )


def load_state_dict_file(path, device='cpu'):
    if not path:
        raise ValueError('Checkpoint path is required')
    if not os.path.exists(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    return torch.load(path, map_location=device)


def initialize_v22_from_checkpoints(architecture, predictor, FLAGS, device):
    base_architecture_state = load_state_dict_file(
        FLAGS.v22_base_architecture, device
    )
    load_result = architecture.load_state_dict(
        base_architecture_state, strict=False
    )
    invalid_missing = [
        key for key in load_result.missing_keys
        if not key.startswith('protein_geometry_projector.')
    ]
    if invalid_missing or load_result.unexpected_keys:
        raise ValueError(
            'MFCLDTA architecture checkpoint is incompatible with GIMF-v2.2: '
            f'missing={invalid_missing}, unexpected={load_result.unexpected_keys}'
        )

    base_predictor_state = load_state_dict_file(
        FLAGS.v22_base_predictor, device
    )
    base_parameter_count = predictor.load_base_predictor_state(
        base_predictor_state
    )

    geometry_paths = (
        FLAGS.v22_geometry_architecture,
        FLAGS.v22_interaction_predictor,
    )
    if bool(geometry_paths[0]) != bool(geometry_paths[1]):
        raise ValueError(
            'v22_geometry_architecture and v22_interaction_predictor '
            'must be provided together'
        )
    geometry_parameter_count = 0
    interaction_parameter_count = 0
    if geometry_paths[0]:
        geometry_state = load_state_dict_file(geometry_paths[0], device)
        current_architecture_state = architecture.state_dict()
        compatible_geometry_state = {
            key: value for key, value in geometry_state.items()
            if (key.startswith('protein_geometry_projector.')
                and key in current_architecture_state
                and current_architecture_state[key].shape == value.shape)
        }
        if not compatible_geometry_state:
            raise ValueError(
                'GIMF-v2.1 architecture checkpoint has no compatible '
                'protein geometry projector parameters'
            )
        architecture.load_state_dict(
            compatible_geometry_state, strict=False
        )
        geometry_parameter_count = len(compatible_geometry_state)
        interaction_state = load_state_dict_file(geometry_paths[1], device)
        interaction_parameter_count = predictor.load_interaction_state(
            interaction_state
        )

    predictor.reset_correction_output()
    print('GIMF-v2.2 protected base architecture:', FLAGS.v22_base_architecture)
    print('GIMF-v2.2 protected base predictor:', FLAGS.v22_base_predictor)
    print('Loaded base predictor tensors:', base_parameter_count)
    print('Loaded geometry projector tensors:', geometry_parameter_count)
    print('Loaded interaction tensors:', interaction_parameter_count)
    print('Prediction correction output reset to zero')


def build_v22_optimizer(architecture, predictor, LR, FLAGS):
    architecture.v22_backbone_frozen = FLAGS.backbone_lr_scale == 0
    predictor.v22_base_frozen = FLAGS.base_predictor_lr_scale == 0
    architecture_backbone = []
    architecture_geometry = []
    for name, parameter in architecture.named_parameters():
        if name.startswith('protein_geometry_projector.'):
            architecture_geometry.append(parameter)
        else:
            architecture_backbone.append(parameter)

    predictor_base = list(predictor.base_mlp.parameters())
    predictor_base_ids = {id(parameter) for parameter in predictor_base}
    predictor_residual = [
        parameter for parameter in predictor.parameters()
        if id(parameter) not in predictor_base_ids
    ]
    group_specs = [
        (
            'architecture_backbone', architecture_backbone,
            FLAGS.backbone_lr_scale,
        ),
        (
            'protected_base_predictor', predictor_base,
            FLAGS.base_predictor_lr_scale,
        ),
        (
            'geometry_residual_branch',
            architecture_geometry + predictor_residual,
            FLAGS.new_branch_lr_scale,
        ),
    ]
    parameter_groups = []
    for group_name, parameters, lr_scale in group_specs:
        if lr_scale == 0:
            for parameter in parameters:
                parameter.requires_grad_(False)
            print('Optimizer group', group_name, 'is frozen')
            continue
        parameter_groups.append({
            'params': parameters,
            'lr': LR * lr_scale,
            'group_name': group_name,
        })
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=FLAGS.optimizer_weight_decay,
    )
    for group in optimizer.param_groups:
        print('Optimizer group', group['group_name'], 'lr =', group['lr'])
    return optimizer


def initialize_v23_from_checkpoints(architecture, predictor, FLAGS, device):
    architecture_state = load_state_dict_file(
        FLAGS.v23_anchor_architecture, device
    )
    architecture.load_state_dict(architecture_state, strict=True)
    predictor_state = load_state_dict_file(
        FLAGS.v23_anchor_predictor, device
    )
    loaded_predictor_tensors = predictor.load_anchor_state(predictor_state)
    print('GIMF-v2.3 protected anchor architecture:',
          FLAGS.v23_anchor_architecture)
    print('GIMF-v2.3 protected anchor predictor:',
          FLAGS.v23_anchor_predictor)
    print('Loaded anchor predictor tensors:', loaded_predictor_tensors)
    print('Reliability calibration output reset to zero')


def build_v23_optimizer(architecture, predictor, LR, FLAGS):
    architecture.v23_anchor_frozen = True
    predictor.v23_anchor_frozen = True
    for parameter in architecture.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.calibration_head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [{
            'params': list(predictor.calibration_head.parameters()),
            'lr': LR,
            'group_name': 'reliability_calibrator',
        }],
        weight_decay=FLAGS.optimizer_weight_decay,
    )
    print('Optimizer group reliability_calibrator lr =', LR)
    print('Trainable GIMF-v2.3 parameter tensors:',
          sum(1 for parameter in predictor.parameters()
              if parameter.requires_grad))
    print('Trainable GIMF-v2.3 scalar parameters:',
          sum(parameter.numel() for parameter in predictor.parameters()
              if parameter.requires_grad))
    return optimizer


def initialize_v24_from_checkpoints(architecture, predictor, FLAGS, device):
    architecture_state = load_state_dict_file(
        FLAGS.v24_anchor_architecture, device
    )
    architecture.load_state_dict(architecture_state, strict=True)
    predictor_state = load_state_dict_file(
        FLAGS.v24_anchor_predictor, device
    )
    loaded_predictor_tensors = predictor.load_anchor_state(predictor_state)
    print('GIMF-v2.4 protected anchor architecture:',
          FLAGS.v24_anchor_architecture)
    print('GIMF-v2.4 protected anchor predictor:',
          FLAGS.v24_anchor_predictor)
    print('Loaded anchor predictor tensors:', loaded_predictor_tensors)
    print('Metric-aligned correction output reset to zero')


def build_v24_optimizer(architecture, predictor, LR, FLAGS):
    architecture.v24_anchor_frozen = True
    predictor.v24_anchor_frozen = True
    for parameter in architecture.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.metric_head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [{
            'params': list(predictor.metric_head.parameters()),
            'lr': LR,
            'group_name': 'metric_aligned_interaction_head',
        }],
        weight_decay=FLAGS.optimizer_weight_decay,
    )
    print('Optimizer group metric_aligned_interaction_head lr =', LR)
    print('Trainable GIMF-v2.4 parameter tensors:',
          sum(1 for parameter in predictor.parameters()
              if parameter.requires_grad))
    print('Trainable GIMF-v2.4 scalar parameters:',
          sum(parameter.numel() for parameter in predictor.parameters()
              if parameter.requires_grad))
    return optimizer


def initialize_v3_from_checkpoints(architecture, predictor, FLAGS, device):
    architecture_state = load_state_dict_file(
        FLAGS.v3_anchor_architecture, device
    )
    architecture.load_state_dict(architecture_state, strict=True)
    predictor_state = load_state_dict_file(
        FLAGS.v3_anchor_predictor, device
    )
    loaded_predictor_tensors = predictor.load_anchor_state(predictor_state)
    print('GIMF-v3 structure-interaction anchor architecture:',
          FLAGS.v3_anchor_architecture)
    print('GIMF-v3 structure-interaction anchor predictor:',
          FLAGS.v3_anchor_predictor)
    print('Loaded GIMF-v2.1 predictor tensors:', loaded_predictor_tensors)
    print('Captured L2-SP references for selective fine-tuning')


def build_v3_optimizer(architecture, predictor, LR, FLAGS):
    architecture.v3_selective_finetune = True
    predictor.v3_selective_finetune = True
    for parameter in architecture.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)

    projector_parameters = []
    for name, parameter in architecture.named_parameters():
        if name.startswith('protein_geometry_projector.'):
            parameter.requires_grad_(True)
            projector_parameters.append(parameter)

    geometry_parameters = []
    output_parameters = []
    for name, parameter in predictor.named_parameters():
        if name.startswith('mlp.layers.2.'):
            parameter.requires_grad_(True)
            output_parameters.append(parameter)
        elif predictor.is_v3_trainable_parameter(name):
            parameter.requires_grad_(True)
            geometry_parameters.append(parameter)

    group_specs = (
        (
            'protein_geometry_projector', projector_parameters,
            FLAGS.v3_projector_lr_scale,
        ),
        (
            'pocket_structure_interaction', geometry_parameters,
            FLAGS.v3_geometry_lr_scale,
        ),
        (
            'final_affinity_layer', output_parameters,
            FLAGS.v3_output_lr_scale,
        ),
    )
    parameter_groups = []
    for group_name, parameters, lr_scale in group_specs:
        if not parameters:
            raise ValueError(f'GIMF-v3 optimizer group is empty: {group_name}')
        parameter_groups.append({
            'params': parameters,
            'lr': LR * lr_scale,
            'group_name': group_name,
        })
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=FLAGS.optimizer_weight_decay,
    )
    for group in optimizer.param_groups:
        print('Optimizer group', group['group_name'], 'lr =', group['lr'])
    trainable_tensors = [
        parameter for parameter in list(architecture.parameters())
        + list(predictor.parameters()) if parameter.requires_grad
    ]
    print('Trainable GIMF-v3 parameter tensors:', len(trainable_tensors))
    print('Trainable GIMF-v3 scalar parameters:',
          sum(parameter.numel() for parameter in trainable_tensors))
    return optimizer

def get_affinity_graph(dataset, adj, num_pos, pos_threshold):
    dataset_path = 'data/' + dataset + '/'
    num_drug, num_target = adj.shape[0], adj.shape[1]

    dt_ = adj.copy()
    dt_ = np.where(dt_ >= pos_threshold, 1.0, 0.0)
    dtd = np.matmul(dt_, dt_.T)
    dtd = dtd / dtd.sum(axis=-1).reshape(-1, 1)
    dtd = np.nan_to_num(dtd)
    dtd += np.eye(num_drug, num_drug)
    dtd = dtd.astype("float32")
    d_d = np.loadtxt(dataset_path + 'drug-drug-sim.txt', delimiter=',')
    dAll = dtd + d_d
    drug_pos = np.zeros((num_drug, num_drug))
    for i in range(len(dAll)):
        one = dAll[i].nonzero()[0]
        if len(one) > num_pos:
            oo = np.argsort(-dAll[i, one])
            sele = one[oo[:num_pos]]
            drug_pos[i, sele] = 1
        else:
            drug_pos[i, one] = 1
    drug_pos = sp.coo_matrix(drug_pos)
    drug_pos = sparse_mx_to_torch_sparse_tensor(drug_pos)

    td_ = adj.T.copy()
    td_ = np.where(td_ >= pos_threshold, 1.0, 0.0)
    tdt = np.matmul(td_, td_.T)
    tdt = tdt / tdt.sum(axis=-1).reshape(-1, 1)
    tdt = np.nan_to_num(tdt)
    tdt += np.eye(num_target, num_target)
    tdt = tdt.astype("float32")
    t_t = np.loadtxt(dataset_path + 'target-target-sim.txt', delimiter=',')
    tAll = tdt + t_t
    target_pos = np.zeros((num_target, num_target))
    for i in range(len(tAll)):
        one = tAll[i].nonzero()[0]
        if len(one) > num_pos:
            oo = np.argsort(-tAll[i, one])
            sele = one[oo[:num_pos]]
            target_pos[i, sele] = 1
        else:
            target_pos[i, one] = 1
    target_pos = sp.coo_matrix(target_pos)
    target_pos = sparse_mx_to_torch_sparse_tensor(target_pos)

    if dataset == "davis":
        adj[adj != 0] -= 5
        adj_norm = minMaxNormalize(adj, 0)
    elif dataset == "kiba":
        adj_refine = denseAffinityRefine(adj.T, 150)
        adj_refine = denseAffinityRefine(adj_refine.T, 40)
        adj_norm = minMaxNormalize(adj_refine, 0)
    adj_1 = adj_norm
    adj_2 = adj_norm.T
    adj = np.concatenate((
        np.concatenate((np.zeros([num_drug, num_drug]), adj_1), 1),
        np.concatenate((adj_2, np.zeros([num_target, num_target])), 1)
    ), 0)
    train_row_ids, train_col_ids = np.where(adj != 0)
    edge_indexs = np.concatenate((
        np.expand_dims(train_row_ids, 0),
        np.expand_dims(train_col_ids, 0)
    ), 0)
    edge_weights = adj[train_row_ids, train_col_ids]
    node_type_features = np.concatenate((
        np.tile(np.array([1, 0]), (num_drug, 1)),
        np.tile(np.array([0, 1]), (num_target, 1))
    ), 0)
    adj_features = np.zeros_like(adj)
    adj_features[adj != 0] = 1
    features = np.concatenate((node_type_features, adj_features), 1)
    affinity_graph = DATA.Data(x=torch.Tensor(features), adj=torch.Tensor(adj),
                               edge_index=torch.LongTensor(edge_indexs))
    affinity_graph.__setitem__("edge_weight", torch.Tensor(edge_weights))
    affinity_graph.__setitem__("num_drug", num_drug)
    affinity_graph.__setitem__("num_target", num_target)

    return affinity_graph, drug_pos, target_pos

def create_dataset_for_train_test(affinity, dataset, fold):
    # load dataset
    dataset_path = 'data/' + dataset + '/'

    train_fold_origin = json.load(open(dataset_path + 'train_set.txt'))
    train_folds = []
    for i in range(len(train_fold_origin)):
        if i != fold:
            train_folds += train_fold_origin[i]
    test_fold = json.load(open(dataset_path + 'test_set.txt')) if fold == -100 else train_fold_origin[fold]


    rows, cols = np.where(np.isnan(affinity) == False)
    train_rows, train_cols = rows[train_folds], cols[train_folds]

    train_Y = affinity[train_rows, train_cols]
    train_dataset = DTADataset(drug_ids=train_rows, target_ids=train_cols, y=train_Y)

    test_rows, test_cols = rows[test_fold], cols[test_fold]
    test_Y = affinity[test_rows, test_cols]
    test_dataset = DTADataset(drug_ids=test_rows, target_ids=test_cols, y=test_Y)

    return train_dataset, test_dataset


def write_run_result(metrics, **extra):
    path = os.environ.get("GIMF_RESULT_FILE")
    if not path:
        return
    save_result(path, dict(metrics=list(map(float, metrics)), **extra))


def train_test():
    FLAGS = argparser()
    if FLAGS.disable_3d_geometry:
        FLAGS.max_geometry_ratio = 0.0
        FLAGS.structure_contrast_weight = 0.0
        FLAGS.pocket_entropy_weight = 0.0
    if FLAGS.checkpoint_interval < 0:
        raise ValueError('checkpoint_interval cannot be negative')
    if FLAGS.target_epoch < 0:
        raise ValueError('target_epoch cannot be negative')
    if FLAGS.evaluation_interval <= 0:
        raise ValueError('evaluation_interval must be positive')
    if FLAGS.early_stopping_patience < 0:
        raise ValueError('early_stopping_patience cannot be negative')
    if FLAGS.early_stopping_min_delta < 0:
        raise ValueError('early_stopping_min_delta cannot be negative')
    if FLAGS.ssl_weight < 0:
        raise ValueError('ssl_weight cannot be negative')
    if FLAGS.residual_penalty_weight < 0:
        raise ValueError('residual_penalty_weight cannot be negative')
    if min(FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2) <= 0:
        raise ValueError('absolute metric targets must be positive')
    if FLAGS.metric_rank_weight < 0 or FLAGS.metric_rm2_weight < 0:
        raise ValueError('metric-aligned loss weights cannot be negative')
    if FLAGS.metric_rank_temperature <= 0:
        raise ValueError('metric_rank_temperature must be positive')
    if FLAGS.metric_rank_min_gap < 0:
        raise ValueError('metric_rank_min_gap cannot be negative')
    if not 0 < FLAGS.metric_hard_fraction <= 1:
        raise ValueError('metric_hard_fraction must be in (0, 1]')
    if FLAGS.metric_num_pairs <= 0:
        raise ValueError('metric_num_pairs must be positive')
    if not 0 <= FLAGS.metric_head_dropout < 1:
        raise ValueError('metric_head_dropout must be in [0, 1)')
    if min(
        FLAGS.structure_contrast_weight,
        FLAGS.pocket_entropy_weight,
        FLAGS.anchor_parameter_weight,
    ) < 0:
        raise ValueError('GIMF-v3 auxiliary loss weights cannot be negative')
    if FLAGS.structure_contrast_temperature <= 0:
        raise ValueError('structure_contrast_temperature must be positive')
    if min(
        FLAGS.v3_projector_lr_scale,
        FLAGS.v3_geometry_lr_scale,
        FLAGS.v3_output_lr_scale,
    ) <= 0:
        raise ValueError('GIMF-v3 learning-rate scales must be positive')

    resume_state_payload = None
    if FLAGS.resume_state:
        if not os.path.exists(FLAGS.resume_state):
            raise FileNotFoundError(
                f'Resume state not found: {FLAGS.resume_state}'
            )
        resume_state_payload = torch.load(
            FLAGS.resume_state, map_location='cpu', weights_only=False
        )
        if resume_state_payload.get('format_version') != 1:
            raise ValueError('Unsupported resume state format')
        resumed_epoch = int(resume_state_payload['completed_epoch'])
        if FLAGS.start_epoch not in (0, resumed_epoch):
            raise ValueError(
                f'start_epoch {FLAGS.start_epoch} does not match '
                f'resume state epoch {resumed_epoch}'
            )
        FLAGS.start_epoch = resumed_epoch

    if FLAGS.target_epoch:
        if FLAGS.target_epoch <= FLAGS.start_epoch:
            raise ValueError(
                'target_epoch must be greater than the completed epoch'
            )
        NUM_EPOCHS = FLAGS.target_epoch - FLAGS.start_epoch
    else:
        NUM_EPOCHS = FLAGS.num_epochs

    setup_seed(FLAGS.seed)
    dataset = FLAGS.dataset
    cuda_name = f'cuda:{FLAGS.cuda_id}'
    TRAIN_BATCH_SIZE = FLAGS.batch_size
    TEST_BATCH_SIZE = FLAGS.batch_size
    LR = FLAGS.lr
    tau = FLAGS.tau
    lam = FLAGS.lam
    num_pos=FLAGS.num_pos
    pos_threshold=FLAGS.pos_threshold
    Architecture = MFCLDTA
    fold = FLAGS.fold
    protocol = FLAGS.experiment_protocol
    if FLAGS.split_mode != 'standard':
        if protocol not in ('validation', 'selected_test'):
            raise ValueError(
                'Cold split mode requires validation or selected_test protocol'
            )
        if not FLAGS.cold_split_path:
            raise ValueError('Cold split mode requires --cold_split_path')
    if protocol == 'selected_test' and not FLAGS.eval_only:
        raise ValueError('selected_test protocol requires eval_only')
    if protocol != 'legacy' and fold != -100:
        raise ValueError(
            'fold cross-validation and the formal validation/final protocols '
            'cannot be enabled together'
        )
    model_name = Architecture.__name__
    geometry_model_count = sum((
        bool(FLAGS.gimf_v2),
        bool(FLAGS.gimf_v21),
        bool(FLAGS.gimf_v22),
        bool(FLAGS.gimf_v23),
        bool(FLAGS.gimf_v24),
        bool(FLAGS.gimf_v3),
    ))
    if geometry_model_count > 1:
        raise ValueError(
            "Use only one GIMF geometry model flag"
        )
    use_geometry_model = (
        FLAGS.gimf_v2 or FLAGS.gimf_v21 or FLAGS.gimf_v22
        or FLAGS.gimf_v23 or FLAGS.gimf_v24 or FLAGS.gimf_v3
    )
    if use_geometry_model:
        if FLAGS.geometry_tokens <= 0 or FLAGS.pocket_tokens <= 0:
            raise ValueError("geometry_tokens and pocket_tokens must be positive")
        if FLAGS.pocket_tokens > FLAGS.geometry_tokens:
            raise ValueError("pocket_tokens cannot exceed geometry_tokens")
    if (FLAGS.gimf_v21 or FLAGS.gimf_v22 or FLAGS.gimf_v23
            or FLAGS.gimf_v24 or FLAGS.gimf_v3):
        if FLAGS.soft_pocket_temperature <= 0:
            raise ValueError("soft_pocket_temperature must be positive")
        if not 0 <= FLAGS.max_geometry_ratio <= 1:
            raise ValueError("max_geometry_ratio must be in [0, 1]")
    if FLAGS.gimf_v22 or FLAGS.gimf_v23 or FLAGS.gimf_v24:
        if FLAGS.max_prediction_delta <= 0:
            raise ValueError('max_prediction_delta must be positive')
        if FLAGS.optimizer_weight_decay < 0:
            raise ValueError('optimizer_weight_decay cannot be negative')
    if FLAGS.gimf_v3 and FLAGS.optimizer_weight_decay < 0:
        raise ValueError('optimizer_weight_decay cannot be negative')
    if FLAGS.gimf_v3:
        required_metric = "mse" if dataset == "kiba" else "target2"
        if FLAGS.selection_metric != required_metric:
            raise ValueError(f"GIMF-v3 on {dataset} requires selection_metric {required_metric}")
        if FLAGS.ranking_loss:
            raise ValueError(
                'GIMF-v3 metric losses cannot be combined with the legacy '
                'ranking_loss flag'
            )
        model_name = "GIMFv3-" + model_name
    elif FLAGS.gimf_v24:
        if FLAGS.selection_metric != 'target2':
            raise ValueError(
                'GIMF-v2.4 requires selection_metric target2'
            )
        if FLAGS.ranking_loss:
            raise ValueError(
                'GIMF-v2.4 metric-aligned loss cannot be combined with '
                'the legacy ranking_loss flag'
            )
        model_name = "GIMFv24-" + model_name
    elif FLAGS.gimf_v22:
        if min(
            FLAGS.backbone_lr_scale,
            FLAGS.base_predictor_lr_scale,
            FLAGS.new_branch_lr_scale,
        ) < 0:
            raise ValueError('GIMF-v2.2 learning-rate scales cannot be negative')
        if FLAGS.new_branch_lr_scale == 0:
            raise ValueError('GIMF-v2.2 new branch learning-rate scale must be positive')
        model_name = "GIMFv22-" + model_name
    elif FLAGS.gimf_v23:
        model_name = "GIMFv23-" + model_name
    elif FLAGS.gimf_v21:
        model_name = "GIMFv21-" + model_name
    elif FLAGS.gimf_v2:
        model_name = "GIMFv2-" + model_name
    elif FLAGS.gimf_fusion:
        model_name = "GIMF-" + model_name
    elif FLAGS.cross_attention_predictor:
        model_name = "CA-" + model_name
    elif FLAGS.pair_aware_predictor:
        model_name = "PA-" + model_name
    if fold != -100:
        model_name += f"-{fold}"

    variant_tag = 'no3d' if FLAGS.disable_3d_geometry else 'full'
    state_tag = (
        f'{protocol}_{FLAGS.split_mode}_{variant_tag}_seed{FLAGS.seed}'
    )
    if protocol == 'validation' and FLAGS.split_mode == 'standard':
        state_tag += f'_fold{FLAGS.validation_fold}'
    state_checkpoint_path = FLAGS.state_checkpoint_path or (
        f'models/training_state/{dataset}/'
        f'{model_name}_{state_tag}_latest.pt'
    )
    state_metadata = {
        'dataset': dataset,
        'model_name': model_name,
        'protocol': protocol,
        'split_mode': FLAGS.split_mode,
        'cold_split_path': os.path.abspath(FLAGS.cold_split_path)
        if FLAGS.cold_split_path else '',
        'cold_validation_fraction': FLAGS.cold_validation_fraction,
        'cold_test_fraction': FLAGS.cold_test_fraction,
        'seed': FLAGS.seed,
        'validation_fold': FLAGS.validation_fold,
        'selection_metric': FLAGS.selection_metric,
        'batch_size': TRAIN_BATCH_SIZE,
        'learning_rate': LR,
        'tau': tau,
        'lam': lam,
        'dynamic_cl': FLAGS.dynamic_cl,
        'gimf_v2': FLAGS.gimf_v2,
        'gimf_v21': FLAGS.gimf_v21,
        'attn_heads': FLAGS.attn_heads,
        'num_graph_tokens': FLAGS.num_graph_tokens,
        'geometry_tokens': FLAGS.geometry_tokens,
        'pocket_tokens': FLAGS.pocket_tokens,
        'soft_pocket_temperature': FLAGS.soft_pocket_temperature,
        'max_geometry_ratio': FLAGS.max_geometry_ratio,
        'disable_3d_geometry': FLAGS.disable_3d_geometry,
    }
    if FLAGS.gimf_v3:
        state_metadata.update({
            'gimf_v3': True,
            'ssl_weight': FLAGS.ssl_weight,
            'optimizer_weight_decay': FLAGS.optimizer_weight_decay,
            'metric_rank_weight': FLAGS.metric_rank_weight,
            'metric_rm2_weight': FLAGS.metric_rm2_weight,
            'metric_rank_temperature': FLAGS.metric_rank_temperature,
            'metric_rank_min_gap': FLAGS.metric_rank_min_gap,
            'metric_hard_fraction': FLAGS.metric_hard_fraction,
            'metric_num_pairs': FLAGS.metric_num_pairs,
            'structure_contrast_weight': FLAGS.structure_contrast_weight,
            'structure_contrast_temperature': (
                FLAGS.structure_contrast_temperature
            ),
            'pocket_entropy_weight': FLAGS.pocket_entropy_weight,
            'anchor_parameter_weight': FLAGS.anchor_parameter_weight,
            'v3_projector_lr_scale': FLAGS.v3_projector_lr_scale,
            'v3_geometry_lr_scale': FLAGS.v3_geometry_lr_scale,
            'v3_output_lr_scale': FLAGS.v3_output_lr_scale,
            'target_mse': FLAGS.target_mse,
            'target_ci': FLAGS.target_ci,
            'target_rm2': FLAGS.target_rm2,
        })
    elif FLAGS.gimf_v22:
        state_metadata.update({
            'gimf_v22': True,
            'ssl_weight': FLAGS.ssl_weight,
            'max_prediction_delta': FLAGS.max_prediction_delta,
            'prediction_gate_bias': FLAGS.prediction_gate_bias,
            'residual_penalty_weight': FLAGS.residual_penalty_weight,
            'optimizer_weight_decay': FLAGS.optimizer_weight_decay,
            'backbone_lr_scale': FLAGS.backbone_lr_scale,
            'base_predictor_lr_scale': FLAGS.base_predictor_lr_scale,
            'new_branch_lr_scale': FLAGS.new_branch_lr_scale,
        })
    elif FLAGS.gimf_v23:
        state_metadata.update({
            'gimf_v23': True,
            'ssl_weight': FLAGS.ssl_weight,
            'max_prediction_delta': FLAGS.max_prediction_delta,
            'residual_penalty_weight': FLAGS.residual_penalty_weight,
            'optimizer_weight_decay': FLAGS.optimizer_weight_decay,
        })
    elif FLAGS.gimf_v24:
        state_metadata.update({
            'gimf_v24': True,
            'ssl_weight': FLAGS.ssl_weight,
            'max_prediction_delta': FLAGS.max_prediction_delta,
            'residual_penalty_weight': FLAGS.residual_penalty_weight,
            'optimizer_weight_decay': FLAGS.optimizer_weight_decay,
            'metric_head_dropout': FLAGS.metric_head_dropout,
            'metric_rank_weight': FLAGS.metric_rank_weight,
            'metric_rm2_weight': FLAGS.metric_rm2_weight,
            'metric_rank_temperature': FLAGS.metric_rank_temperature,
            'metric_rank_min_gap': FLAGS.metric_rank_min_gap,
            'metric_hard_fraction': FLAGS.metric_hard_fraction,
            'metric_num_pairs': FLAGS.metric_num_pairs,
            'target_mse': FLAGS.target_mse,
            'target_ci': FLAGS.target_ci,
            'target_rm2': FLAGS.target_rm2,
        })

    print("Dataset:", dataset)
    print("Random seed:", FLAGS.seed)
    print("Experiment protocol:", protocol)
    print("Split mode:", FLAGS.split_mode)
    print("Run variant:", variant_tag)
    print("3D geometry contribution disabled:", FLAGS.disable_3d_geometry)
    if FLAGS.split_mode != 'standard':
        print("Cold split manifest:", FLAGS.cold_split_path)
        print(
            "Cold validation/test fractions:",
            FLAGS.cold_validation_fraction, FLAGS.cold_test_fraction
        )
    if protocol in ('validation', 'selected_test'):
        print("Validation fold:", FLAGS.validation_fold)
    if protocol == 'validation':
        print("Selection metric:", FLAGS.selection_metric)
        if FLAGS.selection_metric == 'target2':
            print(
                "Absolute targets MSE/CI/RM2:",
                FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2
            )
        print("Validation interval:", FLAGS.evaluation_interval)
        print("Early stopping patience:", FLAGS.early_stopping_patience)
        print("Early stopping minimum delta:", FLAGS.early_stopping_min_delta)
    print("Cuda name:", cuda_name)
    print("Epochs in this run:", NUM_EPOCHS)
    print("Start epoch:", FLAGS.start_epoch)
    print("Target epoch:", FLAGS.start_epoch + NUM_EPOCHS)
    print("Checkpoint interval:", FLAGS.checkpoint_interval)
    if FLAGS.checkpoint_interval:
        print("Latest state checkpoint:", state_checkpoint_path)
    print('batch size', TRAIN_BATCH_SIZE)
    print("Learning rate:", LR)
    print("Dynamic CL:", FLAGS.dynamic_cl)
    if FLAGS.dynamic_cl:
        print("tau schedule:", FLAGS.tau_start, "->", FLAGS.tau_end)
        print("lam schedule:", FLAGS.lam_start, "->", FLAGS.lam_end)
        print("ssl weight schedule:", FLAGS.ssl_weight_start, "->", FLAGS.ssl_weight_end)
        print("warmup epochs:", FLAGS.warmup_epochs)
    else:
        print("Fixed SSL weight:", FLAGS.ssl_weight)
    print("Graph Transformer:", FLAGS.graph_transformer)
    if FLAGS.graph_transformer:
        print("Graph Transformer scope:", FLAGS.graph_transformer_scope)
        print("Graph Transformer heads:", FLAGS.gt_heads)
        print("Graph Transformer dropout:", FLAGS.gt_dropout)
    print("Drug 3D:", FLAGS.drug_3d)
    if FLAGS.drug_3d:
        print("Drug 3D cutoff:", FLAGS.drug_3d_cutoff)
        print("Drug 3D fusion:", FLAGS.drug_3d_fusion)
        print("Drug 3D SSL weight:", FLAGS.drug_3d_ssl_weight)
        print("Drug 3D residual weight:", FLAGS.drug_3d_residual_weight)
    print("Pair-aware predictor:", FLAGS.pair_aware_predictor)
    print("GIMF fusion:", FLAGS.gimf_fusion)
    print("GIMF v2 protein geometry:", FLAGS.gimf_v2)
    print("GIMF v2.1 bounded soft geometry:", FLAGS.gimf_v21)
    print("GIMF v2.2 protected residual prediction:", FLAGS.gimf_v22)
    print("GIMF v2.3 protected reliability calibration:", FLAGS.gimf_v23)
    print("GIMF v2.4 metric-aligned interaction correction:", FLAGS.gimf_v24)
    print("GIMF v3 structure-activated interaction learning:", FLAGS.gimf_v3)
    if use_geometry_model:
        print("Geometry tokens:", FLAGS.geometry_tokens)
        print("Pocket tokens:", FLAGS.pocket_tokens)
    if (FLAGS.gimf_v21 or FLAGS.gimf_v22 or FLAGS.gimf_v23
            or FLAGS.gimf_v24 or FLAGS.gimf_v3):
        print("Soft pocket temperature:", FLAGS.soft_pocket_temperature)
        print("Maximum geometry ratio:", FLAGS.max_geometry_ratio)
    if FLAGS.gimf_v3:
        print("Structure contrast weight:", FLAGS.structure_contrast_weight)
        print("Structure contrast temperature:",
              FLAGS.structure_contrast_temperature)
        print("Pocket entropy weight:", FLAGS.pocket_entropy_weight)
        print("Anchor parameter weight:", FLAGS.anchor_parameter_weight)
        print("Metric rank loss weight:", FLAGS.metric_rank_weight)
        print("Metric RM2 loss weight:", FLAGS.metric_rm2_weight)
        print("GIMF-v3 LR scales projector/interaction/output:",
              FLAGS.v3_projector_lr_scale,
              FLAGS.v3_geometry_lr_scale,
              FLAGS.v3_output_lr_scale)
        print("AdamW weight decay:", FLAGS.optimizer_weight_decay)
    elif FLAGS.gimf_v22:
        print("Maximum prediction delta:", FLAGS.max_prediction_delta)
        print("Prediction gate initial bias:", FLAGS.prediction_gate_bias)
        print("Prediction residual penalty:", FLAGS.residual_penalty_weight)
        print("AdamW weight decay:", FLAGS.optimizer_weight_decay)
    elif FLAGS.gimf_v23:
        print("Maximum calibration delta:", FLAGS.max_prediction_delta)
        print("Calibration residual penalty:", FLAGS.residual_penalty_weight)
        print("AdamW weight decay:", FLAGS.optimizer_weight_decay)
    elif FLAGS.gimf_v24:
        print("Maximum metric correction delta:", FLAGS.max_prediction_delta)
        print("Metric head dropout:", FLAGS.metric_head_dropout)
        print("Metric rank loss weight:", FLAGS.metric_rank_weight)
        print("Metric RM2 loss weight:", FLAGS.metric_rm2_weight)
        print("Metric rank temperature:", FLAGS.metric_rank_temperature)
        print("Metric hard pair fraction:", FLAGS.metric_hard_fraction)
        print("Metric correction penalty:", FLAGS.residual_penalty_weight)
        print("AdamW weight decay:", FLAGS.optimizer_weight_decay)
    print("Cross-attention predictor:", FLAGS.cross_attention_predictor)
    if use_geometry_model or FLAGS.gimf_fusion or FLAGS.cross_attention_predictor:
        print("Attention heads:", FLAGS.attn_heads)
        print("Graph tokens:", FLAGS.num_graph_tokens)
    print("Ranking loss:", FLAGS.ranking_loss)
    print("Evaluation only:", FLAGS.eval_only)
    if FLAGS.ranking_loss:
        print("Rank weight:", FLAGS.rank_weight)
        print("Rank margin:", FLAGS.rank_margin)
        print("Rank sampled pairs:", FLAGS.rank_num_pairs)
    print("Fold", fold)
    print("Model name:", model_name)
    if protocol == 'validation':
        print("Train and validation; held-out test set is not evaluated")
    elif protocol == 'selected_test':
        print(
            "Evaluate one validation-selected checkpoint on the held-out "
            "test set without rebuilding its training graph"
        )
    elif protocol == 'final':
        print("Final train on all training folds; test is evaluated once")
    else:
        print("Train and test") if fold == -100 else print("Fold of 5-CV:", fold)

    if os.path.exists(f"models/architecture/{dataset}/S1/cross_validation/") is False:
        os.makedirs(f"models/architecture/{dataset}/S1/cross_validation/")
    if os.path.exists(f"models/predictor/{dataset}/S1/cross_validation/") is False:
        os.makedirs(f"models/predictor/{dataset}/S1/cross_validation/")
    if os.path.exists(f"models/architecture/{dataset}/S1/test/") is False:
        os.makedirs(f"models/architecture/{dataset}/S1/test/")
    if os.path.exists(f"models/predictor/{dataset}/S1/test/") is False:
        os.makedirs(f"models/predictor/{dataset}/S1/test/")

    print("\ncreate dataset ......")

    device = torch.device(cuda_name if torch.cuda.is_available() else 'cpu')
    affinity = read_data(dataset)
    if dataset == 'kiba':
        expected_shape = (2111, 229)
        if affinity.shape != expected_shape or int(np.isfinite(affinity).sum()) != 118254:
            raise ValueError('KIBA affinity matrix must contain 2111 drugs, 229 targets, and 118254 labels')
        target_ids = list(json.load(open('data/kiba/targets.txt')))
        if len(target_ids) != expected_shape[1] or target_ids[128] != 'P78527':
            raise ValueError('KIBA target IDs or ordering do not match the standard dataset')
        target_similarity = np.loadtxt('data/kiba/target-target-sim.txt', delimiter=',')
        if target_similarity.shape != (229, 229):
            raise ValueError('KIBA target similarity matrix must have shape (229, 229)')

    (train_data, selection_data, test_data,
     affinity_graph, drug_pos, target_pos) = process_data(
        affinity, dataset, num_pos, pos_threshold,
        protocol=protocol,
        validation_fold=FLAGS.validation_fold,
        split_mode=FLAGS.split_mode,
        split_seed=FLAGS.seed,
        cold_validation_fraction=FLAGS.cold_validation_fraction,
        cold_test_fraction=FLAGS.cold_test_fraction,
        cold_split_path=FLAGS.cold_split_path,
    )
    drug_pos = drug_pos.to(device)
    target_pos = target_pos.to(device)
    print("Training samples:", len(train_data))
    if protocol == 'validation':
        print("Validation samples:", len(selection_data))
    print("Held-out test samples:", len(test_data))
    print("create data loaders ...")

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=TRAIN_BATCH_SIZE, shuffle=True,
                                               collate_fn=collate)
    selection_loader = None
    if selection_data is not None:
        selection_loader = torch.utils.data.DataLoader(
            selection_data, batch_size=TEST_BATCH_SIZE,
            shuffle=False, collate_fn=collate
        )
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=TEST_BATCH_SIZE, shuffle=False, collate_fn=collate)

    print("create drug_graphs_dict and target_graphs_dict ...")
    drug_graphs_dict = torch.load(f'data/{dataset}/drug_graph.pt', map_location='cpu', weights_only=False)
    target_graphs_dict = torch.load(f'data/{dataset}/target_graph.pt', map_location='cpu', weights_only=False)
    drug_seq_embedding = np.load(f'data/{dataset}/drugs_embedding.npy')
    target_seq_embedding = np.load(f'data/{dataset}/targets_embedding.npy')
    if dataset == 'kiba':
        if list(target_graphs_dict) != target_ids or target_seq_embedding.shape[0] != 229:
            raise ValueError('KIBA target graphs and embeddings must match the 229 target IDs in order')
    a=len(drug_graphs_dict)

    print("create drug_graphs_DataLoader and target_graphs_DataLoader ...")
    drug_graphs_Data = GraphDataset(graphs_dict=drug_graphs_dict, dttype="drug", seq=drug_seq_embedding)
    drug_graphs_DataLoader = torch.utils.data.DataLoader(drug_graphs_Data, shuffle=False, collate_fn=collate,
                                                         batch_size=len(drug_graphs_dict))

    drug_3d_graphs_DataLoader = None
    if FLAGS.drug_3d:
        drug_3d_graphs_dict = load_or_create_drug_3d_graph(dataset, distance_cutoff=FLAGS.drug_3d_cutoff)
        drug_3d_graphs_Data = GraphDataset(graphs_dict=drug_3d_graphs_dict, dttype="drug_3d", seq=drug_seq_embedding)
        drug_3d_graphs_DataLoader = torch.utils.data.DataLoader(drug_3d_graphs_Data, shuffle=False,
                                                                collate_fn=collate,
                                                                batch_size=len(drug_3d_graphs_dict))

    target_graphs_Data = GraphDataset(graphs_dict=target_graphs_dict, dttype="target", seq=target_seq_embedding)
    target_graphs_DataLoader = torch.utils.data.DataLoader(target_graphs_Data, shuffle=False, collate_fn=collate,
                                                           batch_size=len(target_graphs_dict))

    protein_geometry_DataLoader = None
    if use_geometry_model:
        protein_geometry_path = FLAGS.protein_geometry_path or (
            f"data/protein_structures/processed/{dataset}_protein_3d_geometry.pt"
        )
        if not os.path.exists(protein_geometry_path):
            raise FileNotFoundError(
                "Protein geometry file not found: "
                f"{protein_geometry_path}. Build it before using a GIMF geometry model."
            )
        print("load protein geometry:", protein_geometry_path)
        protein_geometry_dict = torch.load(protein_geometry_path, map_location="cpu")
        target_keys = list(target_graphs_dict.keys())
        geometry_keys = list(protein_geometry_dict.keys())
        if target_keys != geometry_keys:
            raise ValueError("Protein geometry target order does not match target_graph.pt")
        for target_key in target_keys:
            graph_size = int(target_graphs_dict[target_key][0])
            if (dataset == "kiba" and target_key == "P78527"
                    and protein_geometry_dict[target_key] == {"status": "missing_geometry", "length": 4128}
                    and graph_size == 4128):
                print("KIBA-229 masked protocol: P78527 uses sequence adjacency, no 3D input.")
                continue
            geometry_size = int(protein_geometry_dict[target_key]["pos"].shape[0])
            if graph_size != geometry_size:
                raise ValueError(
                    f"Protein geometry length mismatch for {target_key}: "
                    f"{geometry_size} != {graph_size}"
                )
        protein_geometry_Data = ProteinGeometryDataset(
            geometry_dict=protein_geometry_dict
        )
        protein_geometry_DataLoader = torch.utils.data.DataLoader(
            protein_geometry_Data,
            shuffle=False,
            collate_fn=collate,
            batch_size=len(protein_geometry_dict)
        )
        print("Protein geometry targets:", len(protein_geometry_dict))

    #创建模型
    architecture = Architecture(tau,lam, ns_dims=[affinity_graph.num_drug + affinity_graph.num_target + 2, 512, 256],
                                 mg_init_dim=78, pg_init_dim=54,  embedding_dim=128,dropout_rate=0.2,
                                 use_graph_transformer=FLAGS.graph_transformer,
                                 gt_heads=FLAGS.gt_heads,
                                 gt_dropout=FLAGS.gt_dropout,
                                 graph_transformer_scope=FLAGS.graph_transformer_scope,
                                 use_drug_3d=FLAGS.drug_3d,
                                 drug_3d_init_dim=81,
                                 drug_3d_fusion=FLAGS.drug_3d_fusion,
                                 drug_3d_ssl_weight=FLAGS.drug_3d_ssl_weight,
                                 drug_3d_residual_weight=FLAGS.drug_3d_residual_weight,
                                 use_protein_geometry=use_geometry_model,
                                 protein_geometry_dim=6)
    architecture.to(device)


    if FLAGS.gimf_v3:
        predictor = GIMFv3Predictor(
            embedding_dim=architecture.output_dim,
            token_dim=256,
            attn_heads=FLAGS.attn_heads,
            pocket_tokens=FLAGS.pocket_tokens,
            selection_temperature=FLAGS.soft_pocket_temperature,
            max_geometry_ratio=FLAGS.max_geometry_ratio,
            structure_contrast_temperature=(
                FLAGS.structure_contrast_temperature
            ),
        )
    elif FLAGS.gimf_v24:
        predictor = GIMFv24Predictor(
            embedding_dim=architecture.output_dim,
            token_dim=256,
            attn_heads=FLAGS.attn_heads,
            pocket_tokens=FLAGS.pocket_tokens,
            selection_temperature=FLAGS.soft_pocket_temperature,
            max_geometry_ratio=FLAGS.max_geometry_ratio,
            max_prediction_delta=FLAGS.max_prediction_delta,
            metric_head_dropout=FLAGS.metric_head_dropout,
        )
    elif FLAGS.gimf_v23:
        predictor = GIMFv23Predictor(
            embedding_dim=architecture.output_dim,
            token_dim=256,
            attn_heads=FLAGS.attn_heads,
            pocket_tokens=FLAGS.pocket_tokens,
            selection_temperature=FLAGS.soft_pocket_temperature,
            max_geometry_ratio=FLAGS.max_geometry_ratio,
            max_prediction_delta=FLAGS.max_prediction_delta,
        )
    elif FLAGS.gimf_v22:
        predictor = GIMFv22Predictor(
            embedding_dim=architecture.output_dim,
            token_dim=256,
            attn_heads=FLAGS.attn_heads,
            pocket_tokens=FLAGS.pocket_tokens,
            selection_temperature=FLAGS.soft_pocket_temperature,
            max_geometry_ratio=FLAGS.max_geometry_ratio,
            max_prediction_delta=FLAGS.max_prediction_delta,
            prediction_gate_bias=FLAGS.prediction_gate_bias,
        )
    elif FLAGS.gimf_v21:
        predictor = GIMFv21Predictor(
            embedding_dim=architecture.output_dim,
            token_dim=256,
            attn_heads=FLAGS.attn_heads,
            pocket_tokens=FLAGS.pocket_tokens,
            selection_temperature=FLAGS.soft_pocket_temperature,
            max_geometry_ratio=FLAGS.max_geometry_ratio
        )
    elif FLAGS.gimf_v2:
        predictor = GIMFv2Predictor(
            embedding_dim=architecture.output_dim,
            token_dim=256,
            attn_heads=FLAGS.attn_heads,
            pocket_tokens=FLAGS.pocket_tokens
        )
    elif FLAGS.gimf_fusion:
        predictor = GIMFPredictor(embedding_dim=architecture.output_dim,
                                  token_dim=256,
                                  attn_heads=FLAGS.attn_heads)
    elif FLAGS.cross_attention_predictor:
        predictor = CrossAttentionPredictor(embedding_dim=architecture.output_dim,
                                            token_dim=256,
                                            attn_heads=FLAGS.attn_heads)
    elif FLAGS.pair_aware_predictor:
        predictor = PairAwarePredictor(embedding_dim=architecture.output_dim)
    else:
        predictor = Predictor(embedding_dim=architecture.output_dim)
    predictor.to(device)

    resume_paths = (FLAGS.resume_architecture, FLAGS.resume_predictor)
    v22_initialization_paths = (
        FLAGS.v22_base_architecture,
        FLAGS.v22_base_predictor,
        FLAGS.v22_geometry_architecture,
        FLAGS.v22_interaction_predictor,
    )
    v23_initialization_paths = (
        FLAGS.v23_anchor_architecture,
        FLAGS.v23_anchor_predictor,
    )
    v24_initialization_paths = (
        FLAGS.v24_anchor_architecture,
        FLAGS.v24_anchor_predictor,
    )
    v3_initialization_paths = (
        FLAGS.v3_anchor_architecture,
        FLAGS.v3_anchor_predictor,
    )
    initialization_groups = (
        v22_initialization_paths,
        v23_initialization_paths,
        v24_initialization_paths,
        v3_initialization_paths,
    )
    if ((resume_state_payload is not None or any(resume_paths))
            and any(any(group) for group in initialization_groups)):
        raise ValueError(
            'GIMF initialization checkpoints cannot be combined with '
            'resume checkpoints'
        )
    if sum(int(any(group)) for group in initialization_groups) > 1:
        raise ValueError(
            'Do not combine initialization paths from different GIMF versions'
        )
    if resume_state_payload is not None and any(resume_paths):
        raise ValueError(
            'Use resume_state or the architecture/predictor pair, not both'
        )
    if bool(resume_paths[0]) != bool(resume_paths[1]):
        raise ValueError(
            "resume_architecture and resume_predictor must be provided together"
        )
    if protocol == 'selected_test' and not all(resume_paths):
        raise ValueError(
            'selected_test requires the validation-selected '
            'resume_architecture and resume_predictor checkpoint pair'
        )
    if FLAGS.start_epoch < 0:
        raise ValueError("start_epoch cannot be negative")
    if (FLAGS.start_epoch > 0 and not resume_paths[0]
            and resume_state_payload is None):
        raise ValueError("start_epoch > 0 requires resume checkpoints")
    if resume_state_payload is not None:
        validate_resume_metadata(
            resume_state_payload.get('metadata', {}), state_metadata
        )
        architecture.load_state_dict(
            resume_state_payload['architecture']
        )
        predictor.load_state_dict(
            resume_state_payload['predictor']
        )
        restore_rng_state(resume_state_payload.get('rng_state'))
        print('Resume unified state:', FLAGS.resume_state)
        print('Resume after epoch:', FLAGS.start_epoch)
    elif resume_paths[0]:
        if not os.path.exists(resume_paths[0]):
            raise FileNotFoundError(
                f"Architecture checkpoint not found: {resume_paths[0]}"
            )
        if not os.path.exists(resume_paths[1]):
            raise FileNotFoundError(
                f"Predictor checkpoint not found: {resume_paths[1]}"
            )
        architecture.load_state_dict(
            torch.load(resume_paths[0], map_location=device)
        )
        predictor.load_state_dict(
            torch.load(resume_paths[1], map_location=device)
        )
        print("Resume architecture:", resume_paths[0])
        print("Resume predictor:", resume_paths[1])
        print("Resume after epoch:", FLAGS.start_epoch)
    elif FLAGS.gimf_v3:
        if (not FLAGS.v3_anchor_architecture
                or not FLAGS.v3_anchor_predictor):
            raise ValueError(
                'GIMF-v3 requires v3_anchor_architecture and '
                'v3_anchor_predictor when it is not resumed'
            )
        initialize_v3_from_checkpoints(
            architecture, predictor, FLAGS, device
        )
    elif FLAGS.gimf_v24:
        if (not FLAGS.v24_anchor_architecture
                or not FLAGS.v24_anchor_predictor):
            raise ValueError(
                'GIMF-v2.4 requires v24_anchor_architecture and '
                'v24_anchor_predictor when it is not resumed'
            )
        initialize_v24_from_checkpoints(
            architecture, predictor, FLAGS, device
        )
    elif FLAGS.gimf_v22:
        if not FLAGS.v22_base_architecture or not FLAGS.v22_base_predictor:
            raise ValueError(
                'GIMF-v2.2 requires v22_base_architecture and '
                'v22_base_predictor when it is not resumed'
            )
        initialize_v22_from_checkpoints(
            architecture, predictor, FLAGS, device
        )
    elif FLAGS.gimf_v23:
        if (not FLAGS.v23_anchor_architecture
                or not FLAGS.v23_anchor_predictor):
            raise ValueError(
                'GIMF-v2.3 requires v23_anchor_architecture and '
                'v23_anchor_predictor when it is not resumed'
            )
        initialize_v23_from_checkpoints(
            architecture, predictor, FLAGS, device
        )

    if FLAGS.eval_only:
        has_v22_initialization = (
            FLAGS.gimf_v22
            and bool(FLAGS.v22_base_architecture)
            and bool(FLAGS.v22_base_predictor)
        )
        has_v23_initialization = (
            FLAGS.gimf_v23
            and bool(FLAGS.v23_anchor_architecture)
            and bool(FLAGS.v23_anchor_predictor)
        )
        has_v24_initialization = (
            FLAGS.gimf_v24
            and bool(FLAGS.v24_anchor_architecture)
            and bool(FLAGS.v24_anchor_predictor)
        )
        has_v3_initialization = (
            FLAGS.gimf_v3
            and bool(FLAGS.v3_anchor_architecture)
            and bool(FLAGS.v3_anchor_predictor)
        )
        if (not resume_paths[0] and resume_state_payload is None
                and not has_v22_initialization
                and not has_v23_initialization
                and not has_v24_initialization
                and not has_v3_initialization):
            raise ValueError(
                "eval_only requires resume checkpoints or GIMF "
                "initialization checkpoints"
            )
        evaluation_loader = (
            selection_loader if protocol == 'validation' else test_loader
        )
        evaluation_name = (
            'validation' if protocol == 'validation' else 'test'
        )
        print(f"\nevaluating loaded/initialized model on {evaluation_name} data")
        G, P = predicting(
            architecture, predictor, device, evaluation_loader,
            drug_graphs_DataLoader, target_graphs_DataLoader,
            affinity_graph, drug_pos, target_pos,
            drug_3d_graphs_DataLoader=drug_3d_graphs_DataLoader,
            num_graph_tokens=FLAGS.num_graph_tokens,
            protein_geometry_DataLoader=protein_geometry_DataLoader,
            num_geometry_tokens=FLAGS.geometry_tokens
        )
        result = model_evaluate(G, P, dataset)
        print(f"{evaluation_name} evaluation result:", result)
        if FLAGS.selection_metric == 'target2':
            print_target2_status(
                result,
                (FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2),
            )
        if protocol == 'selected_test':
            print('test evaluation count: 1')
            write_run_result(result, seed=FLAGS.seed, count=1, samples=len(test_loader.dataset))
        return


    if protocol in ('validation', 'final') and NUM_EPOCHS <= 0:
        raise ValueError(
            'validation and final protocols require num_epochs > 0'
        )

    optimizer = None
    if FLAGS.gimf_v21:
        params = list(architecture.parameters()) + list(predictor.parameters())
        optimizer = torch.optim.Adam([p for p in params if p.requires_grad], lr=LR)
    elif FLAGS.gimf_v3:
        optimizer = build_v3_optimizer(
            architecture, predictor, LR, FLAGS
        )
    elif FLAGS.gimf_v24:
        optimizer = build_v24_optimizer(
            architecture, predictor, LR, FLAGS
        )
    elif FLAGS.gimf_v22:
        optimizer = build_v22_optimizer(
            architecture, predictor, LR, FLAGS
        )
    elif FLAGS.gimf_v23:
        optimizer = build_v23_optimizer(
            architecture, predictor, LR, FLAGS
        )
    if optimizer is not None:
        if (resume_state_payload is not None
                and resume_state_payload.get('optimizer_state') is not None):
            optimizer.load_state_dict(
                resume_state_payload['optimizer_state']
            )
            print('Restored optimizer state')
        elif resume_state_payload is not None:
            print('Warning: resume state has no optimizer state; using fresh optimizer')

    if protocol == 'validation':
        saved_progress = (
            resume_state_payload.get('progress', {})
            if resume_state_payload is not None else {}
        )
        best_validation_result = saved_progress.get(
            'best_validation_result'
        )
        if best_validation_result is not None:
            best_validation_result = tuple(best_validation_result)
        best_validation_epoch = int(
            saved_progress.get('best_validation_epoch', -1)
        )
        no_improvement_checks = int(
            saved_progress.get('no_improvement_checks', 0)
        )
        if FLAGS.split_mode == 'standard':
            validation_suffix = (
                f'seed{FLAGS.seed}_fold{FLAGS.validation_fold}_'
                f'{variant_tag}_best_{FLAGS.selection_metric}'
            )
        else:
            validation_suffix = (
                f'seed{FLAGS.seed}_{FLAGS.split_mode}_{variant_tag}_'
                f'best_{FLAGS.selection_metric}'
            )
        validation_checkpoint_paths = checkpoint_pair_paths(
            dataset, 'validation', model_name, validation_suffix
        )
        if os.environ.get('GIMF_BEST_DIR'):
            validation_checkpoint_paths = tuple(
                os.path.join(os.environ['GIMF_BEST_DIR'], name + '.pt')
                for name in ('architecture', 'predictor')
            )

        if ((FLAGS.gimf_v22 or FLAGS.gimf_v23 or FLAGS.gimf_v24
                or FLAGS.gimf_v3)
                and resume_state_payload is None
                and not resume_paths[0]):
            print('\nevaluating protected anchor before calibration training')
            G, P = predicting(
                architecture, predictor, device, selection_loader,
                drug_graphs_DataLoader, target_graphs_DataLoader,
                affinity_graph, drug_pos, target_pos,
                drug_3d_graphs_DataLoader=drug_3d_graphs_DataLoader,
                num_graph_tokens=FLAGS.num_graph_tokens,
                protein_geometry_DataLoader=protein_geometry_DataLoader,
                num_geometry_tokens=FLAGS.geometry_tokens
            )
            best_validation_result = model_evaluate(G, P, dataset)
            best_validation_epoch = 0
            no_improvement_checks = 0
            save_checkpoint_pair(
                architecture, predictor, validation_checkpoint_paths
            )
            print(
                'Protected-anchor validation result at epoch 0:',
                best_validation_result
            )
            if FLAGS.selection_metric == 'target2':
                print_target2_status(
                    best_validation_result,
                    (FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2),
                )
            print('Saved epoch-0 protection checkpoint')
    elif protocol == 'legacy':
        if fold != -100:
            best_result = [1000]
        else:
            best_mse_result = None
            best_mse_epoch = -1
            best_ci_result = None
            best_ci_epoch = -1
            best_rm2_result = None
            best_rm2_epoch = -1

    print("start training ...")

    final_epoch_number = FLAGS.start_epoch + NUM_EPOCHS
    for epoch_offset in range(NUM_EPOCHS):
        epoch_number = FLAGS.start_epoch + epoch_offset + 1
        cur_tau, cur_lam, ssl_weight = get_dynamic_cl_params(epoch_number, FLAGS)
        train(architecture, predictor, device, train_loader, drug_graphs_DataLoader, target_graphs_DataLoader, LR,
              epoch_number, TRAIN_BATCH_SIZE, affinity_graph, drug_pos, target_pos,
              tau=cur_tau, lam=cur_lam, ssl_weight=ssl_weight,
              drug_3d_graphs_DataLoader=drug_3d_graphs_DataLoader,
              ranking_loss=FLAGS.ranking_loss,
              rank_weight=FLAGS.rank_weight,
              rank_margin=FLAGS.rank_margin,
              rank_num_pairs=FLAGS.rank_num_pairs,
              num_graph_tokens=FLAGS.num_graph_tokens,
              protein_geometry_DataLoader=protein_geometry_DataLoader,
              num_geometry_tokens=FLAGS.geometry_tokens,
              optimizer=optimizer,
              residual_penalty_weight=FLAGS.residual_penalty_weight,
              metric_aligned_loss=(FLAGS.gimf_v24 or FLAGS.gimf_v3),
              metric_rank_weight=FLAGS.metric_rank_weight,
              metric_rm2_weight=FLAGS.metric_rm2_weight,
              metric_rank_temperature=FLAGS.metric_rank_temperature,
              metric_rank_min_gap=FLAGS.metric_rank_min_gap,
              metric_hard_fraction=FLAGS.metric_hard_fraction,
              metric_num_pairs=FLAGS.metric_num_pairs,
              structure_interaction_loss=FLAGS.gimf_v3,
              structure_contrast_weight=FLAGS.structure_contrast_weight,
              pocket_entropy_weight=FLAGS.pocket_entropy_weight,
              anchor_parameter_weight=FLAGS.anchor_parameter_weight)
        if protocol == 'final':
            if checkpoint_is_due(
                    epoch_number, final_epoch_number,
                    FLAGS.checkpoint_interval):
                save_training_state(
                    state_checkpoint_path, architecture, predictor,
                    epoch_number, state_metadata,
                    optimizer=optimizer
                )
                print(
                    'Saved resumable training state at epoch',
                    epoch_number, ':', state_checkpoint_path
                )
            continue

        if (protocol == 'validation'
                and epoch_number % FLAGS.evaluation_interval != 0
                and epoch_number != final_epoch_number):
            if checkpoint_is_due(
                    epoch_number, final_epoch_number,
                    FLAGS.checkpoint_interval):
                save_training_state(
                    state_checkpoint_path, architecture, predictor,
                    epoch_number, state_metadata,
                    progress={
                        'best_validation_result': best_validation_result,
                        'best_validation_epoch': best_validation_epoch,
                        'no_improvement_checks': no_improvement_checks
                    },
                    optimizer=optimizer
                )
                print(
                    'Saved resumable training state at epoch',
                    epoch_number, ':', state_checkpoint_path
                )
            continue

        G, P = predicting(architecture, predictor, device, selection_loader, drug_graphs_DataLoader,target_graphs_DataLoader,affinity_graph, drug_pos, target_pos,
                          drug_3d_graphs_DataLoader=drug_3d_graphs_DataLoader,
                          num_graph_tokens=FLAGS.num_graph_tokens,
                          protein_geometry_DataLoader=protein_geometry_DataLoader,
                          num_geometry_tokens=FLAGS.geometry_tokens)
        result = model_evaluate(G, P, dataset)
        if protocol == 'validation':
            print('validation result:', result)
            if FLAGS.selection_metric == 'target2':
                print_target2_status(
                    result,
                    (FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2),
                )
            validation_improved = validation_result_is_better(
                result, best_validation_result, FLAGS.selection_metric,
                min_delta=FLAGS.early_stopping_min_delta,
                targets=(
                    FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2
                ),
            )
            if validation_improved:
                best_validation_result = result
                best_validation_epoch = epoch_number
                no_improvement_checks = 0
                save_checkpoint_pair(
                    architecture, predictor, validation_checkpoint_paths
                )
                print(
                    'New best validation', FLAGS.selection_metric.upper(),
                    'at epoch', best_validation_epoch, ':',
                    best_validation_result
                )
            else:
                no_improvement_checks += 1

            should_stop_early = (
                FLAGS.early_stopping_patience > 0
                and no_improvement_checks >= FLAGS.early_stopping_patience
            )
            if (checkpoint_is_due(
                    epoch_number, final_epoch_number,
                    FLAGS.checkpoint_interval)
                    or should_stop_early):
                save_training_state(
                    state_checkpoint_path, architecture, predictor,
                    epoch_number, state_metadata,
                    progress={
                        'best_validation_result': best_validation_result,
                        'best_validation_epoch': best_validation_epoch,
                        'no_improvement_checks': no_improvement_checks
                    },
                    optimizer=optimizer
                )
                print(
                    'Saved resumable training state at epoch',
                    epoch_number, ':', state_checkpoint_path
                )
            if should_stop_early:
                print(
                    'Early stopping at epoch', epoch_number,
                    'after', no_improvement_checks,
                    'validation checks without improvement'
                )
                break
            continue

        print(result)

        if protocol == 'legacy' and fold == -100:
            if best_mse_result is None or result[0] < best_mse_result[0]:
                best_mse_result = result
                best_mse_epoch = epoch_number
                checkpoint_path = f"models/architecture/{dataset}/benchmark/test/{model_name}_best_mse.pt"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(architecture.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
                checkpoint_path = f"models/predictor/{dataset}/benchmark/test/{model_name}_best_mse.pt"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(predictor.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
                print("New best MSE at epoch", best_mse_epoch, ":", best_mse_result)

            if best_ci_result is None or result[1] > best_ci_result[1]:
                best_ci_result = result
                best_ci_epoch = epoch_number
                checkpoint_path = f"models/architecture/{dataset}/benchmark/test/{model_name}_best_ci.pt"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(architecture.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
                checkpoint_path = f"models/predictor/{dataset}/benchmark/test/{model_name}_best_ci.pt"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(predictor.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
                print("New best CI at epoch", best_ci_epoch, ":", best_ci_result)

            if best_rm2_result is None or result[2] > best_rm2_result[2]:
                best_rm2_result = result
                best_rm2_epoch = epoch_number
                checkpoint_path = f"models/architecture/{dataset}/benchmark/test/{model_name}_best_rm2.pt"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(architecture.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
                checkpoint_path = f"models/predictor/{dataset}/benchmark/test/{model_name}_best_rm2.pt"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(predictor.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
                print("New best RM2 at epoch", best_rm2_epoch, ":", best_rm2_result)

        if protocol == 'legacy' and fold != -100 and result[0] < best_result[0]:
            best_result = result
            G = np.array(G)
            P = np.array(P)
            checkpoint_path = f"models/architecture/{dataset}/benchmark/cross_validation/{model_name}.pt"
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(architecture.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)

            checkpoint_path = f"models/predictor/{dataset}/benchmark/cross_validation/{model_name}.pt"
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(predictor.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)
            epo=epoch_number

    if protocol == 'validation':
        print('\nvalidation selection complete')
        print('best validation epoch =', best_validation_epoch)
        print('best validation result:', best_validation_result)
        print('selection metric:', FLAGS.selection_metric)
        if FLAGS.selection_metric == 'target2':
            print_target2_status(
                best_validation_result,
                (FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2),
            )
        print('architecture checkpoint:', validation_checkpoint_paths[0])
        print('predictor checkpoint:', validation_checkpoint_paths[1])
        print('held-out test set evaluation count: 0')
        write_run_result(best_validation_result, seed=FLAGS.seed, epoch=int(best_validation_epoch), count=0)
        return

    if protocol == 'final':
        total_epochs = FLAGS.start_epoch + NUM_EPOCHS
        final_suffix = f'seed{FLAGS.seed}_epoch{total_epochs}'
        final_checkpoint_paths = checkpoint_pair_paths(
            dataset, 'test', model_name, final_suffix
        )
        save_checkpoint_pair(
            architecture, predictor, final_checkpoint_paths
        )
        print('\nfinal held-out test evaluation (one time only)')
        G, P = predicting(
            architecture, predictor, device, test_loader,
            drug_graphs_DataLoader, target_graphs_DataLoader,
            affinity_graph, drug_pos, target_pos,
            drug_3d_graphs_DataLoader=drug_3d_graphs_DataLoader,
            num_graph_tokens=FLAGS.num_graph_tokens,
            protein_geometry_DataLoader=protein_geometry_DataLoader,
            num_geometry_tokens=FLAGS.geometry_tokens
        )
        result = model_evaluate(G, P, dataset)
        print('formal test result:', result)
        if FLAGS.selection_metric == 'target2':
            print_target2_status(
                result,
                (FLAGS.target_mse, FLAGS.target_ci, FLAGS.target_rm2),
            )
        print('test evaluation count: 1')
        print('architecture checkpoint:', final_checkpoint_paths[0])
        print('predictor checkpoint:', final_checkpoint_paths[1])
        return

    if fold == -100:
        checkpoint_path = f"models/architecture/{dataset}/benchmark/test/{model_name}.pt"
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(architecture.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)

        checkpoint_path = f"models/predictor/{dataset}/benchmark/test/{model_name}.pt"
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(predictor.state_dict(), checkpoint_path, _use_new_zipfile_serialization=False)

        print('\npredicting for test data')

        G, P = predicting(architecture, predictor, device, test_loader, drug_graphs_DataLoader, target_graphs_DataLoader,affinity_graph, drug_pos, target_pos,
                          drug_3d_graphs_DataLoader=drug_3d_graphs_DataLoader,
                          num_graph_tokens=FLAGS.num_graph_tokens,
                          protein_geometry_DataLoader=protein_geometry_DataLoader,
                          num_geometry_tokens=FLAGS.geometry_tokens)
        result = model_evaluate(G, P, dataset)
        print("reslut:", result)
        print("\nbest test result selected during training:")
        print("best MSE epoch =", best_mse_epoch)
        print("best MSE result:", best_mse_result)
        print("best CI epoch =", best_ci_epoch)
        print("best CI result:", best_ci_result)
        print("best RM2 epoch =", best_rm2_epoch)
        print("best RM2 result:", best_rm2_result)
    else:
        print(f"\nbest result for fold {fold} of cross validation:")
        print("The best result at epoch =",epo)
        print("reslut:", best_result)

if __name__ == '__main__':
    train_test()
