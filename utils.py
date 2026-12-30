# Code reference from HGR-DTA(https://github.com/Zhaoyang-Chu/HGRL-DTA/)
import os
import pickle, argparse
import random

import numpy as np
from itertools import chain
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence,pack_sequence,pad_packed_sequence
from torch_geometric import data as DATA
from torch_geometric.data import InMemoryDataset, Batch

def argparser():

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, help='Dataset for use', default='davis')
    parser.add_argument('--cuda_id', type=int, help='Cuda for use', default=0)
    parser.add_argument('--num_epochs', type=int, help='Number of epochs to train', default=1000)
    parser.add_argument('--batch_size', type=int, help='Batch size of dataset', default=512)
    parser.add_argument('--lr', type=float, help='Initial learning rate to train', default=0.0002)
    parser.add_argument('--model', type=int, help='Model id', default=0)
    parser.add_argument('--fold', type=int, help='Fold of 5-CV', default=-100)
    parser.add_argument('--dropedge_rate', type=float, help='Rate of edge dropout', default=0.1)
    parser.add_argument('--seed', type=int, help='random seed', default=2)
    parser.add_argument(
        '--experiment_protocol', type=str, default='legacy',
        choices=['legacy', 'validation', 'final', 'selected_test'],
        help=(
            'legacy evaluates the test set during training; validation selects '
            'an epoch on one training fold; final trains on every training fold '
            'and evaluates the test set once; selected_test evaluates a '
            'validation-selected checkpoint once without changing its graph'
        )
    )
    parser.add_argument(
        '--validation_fold', type=int, default=0,
        help='Training fold held out for model selection in validation protocol'
    )
    parser.add_argument(
        '--split_mode', type=str, default='standard',
        choices=['standard', 'cold_drug', 'cold_target', 'cold_both'],
        help=(
            'Dataset split mode. cold_drug and cold_target isolate one entity '
            'type; cold_both isolates both drugs and targets across '
            'train/validation/test partitions.'
        )
    )
    parser.add_argument(
        '--cold_split_path', type=str, default='',
        help=(
            'JSON manifest for a cold split. Validation creates it when it '
            'does not exist; selected_test requires the existing manifest.'
        )
    )
    parser.add_argument(
        '--cold_validation_fraction', type=float, default=1.0 / 6.0,
        help='Fraction of unique cold entities assigned to validation'
    )
    parser.add_argument(
        '--cold_test_fraction', type=float, default=1.0 / 6.0,
        help='Fraction of unique cold entities assigned to held-out test'
    )
    parser.add_argument(
        '--selection_metric', type=str, default='mse',
        choices=['mse', 'ci', 'rm2', 'target2'],
        help='Validation metric used to select the best checkpoint'
    )
    parser.add_argument('--target_mse', type=float, default=0.140,
                        help='Absolute Davis MSE target used by target2 selection')
    parser.add_argument('--target_ci', type=float, default=0.918,
                        help='Absolute Davis CI target used by target2 selection')
    parser.add_argument('--target_rm2', type=float, default=0.808,
                        help='Absolute Davis RM2 target used by target2 selection')
    parser.add_argument('--num_pos', type=int, default=5)    # 3--kiba 10
    parser.add_argument('--pos_threshold', type=float, default=8.0)
    parser.add_argument('--drug_sim_k', type=int, help='Similarity topk of drug', default=2)
    parser.add_argument('--target_sim_k', type=int, help='Similarity topk of target', default=7)
    parser.add_argument('--tau', type=float, default=0.2)   #温度参数
    parser.add_argument('--lam', type=float, default=0.5)   #对比偏置项
    parser.add_argument('--dynamic_cl', action='store_true', help='Use dynamic contrastive learning schedules')
    parser.add_argument('--tau_start', type=float, default=0.4, help='Initial contrastive temperature')
    parser.add_argument('--tau_end', type=float, default=0.1, help='Final contrastive temperature')
    parser.add_argument('--lam_start', type=float, default=0.5, help='Initial contrastive direction weight')
    parser.add_argument('--lam_end', type=float, default=0.5, help='Final contrastive direction weight')
    parser.add_argument('--ssl_weight_start', type=float, default=0.1, help='Initial SSL loss weight')
    parser.add_argument('--ssl_weight_end', type=float, default=1.0, help='Final SSL loss weight')
    parser.add_argument('--ssl_weight', type=float, default=1.0,
                        help='Fixed SSL loss weight when dynamic contrastive learning is disabled')
    parser.add_argument('--warmup_epochs', type=int, default=300, help='Epochs used by dynamic CL schedules')
    parser.add_argument('--graph_transformer', action='store_true', help='Use TransformerConv for drug and target graphs')
    parser.add_argument('--graph_transformer_scope', type=str, default='both', choices=['drug', 'target', 'both'],
                        help='Apply graph transformer to drug graphs, target graphs, or both')
    parser.add_argument('--gt_heads', type=int, default=4, help='Number of attention heads in graph transformer')
    parser.add_argument('--gt_dropout', type=float, default=0.1, help='Dropout rate in graph transformer')
    parser.add_argument('--drug_3d', action='store_true', help='Use RDKit generated drug 3D graph scale')
    parser.add_argument('--drug_3d_cutoff', type=float, default=4.5, help='Distance cutoff for drug 3D graph edges')
    parser.add_argument('--drug_3d_fusion', type=str, default='mean', choices=['mean', 'gated', 'aux_cl', 'reliability'],
                        help='Fusion method for original drug graph and drug 3D graph')
    parser.add_argument('--drug_3d_ssl_weight', type=float, default=0.05,
                        help='Auxiliary 2D-3D drug contrastive loss weight')
    parser.add_argument('--drug_3d_residual_weight', type=float, default=0.1,
                        help='Residual 3D enhancement weight for reliability-aware fusion')
    parser.add_argument('--pair_aware_predictor', action='store_true',
                        help='Use pair-aware adaptive interaction predictor')
    parser.add_argument('--cross_attention_predictor', action='store_true',
                        help='Use token-level gated cross-attention predictor')
    parser.add_argument('--gimf_fusion', action='store_true',
                        help='Use geometry/interaction-guided multi-scale fusion predictor')
    parser.add_argument('--gimf_v2', action='store_true',
                        help='Use drug-conditioned local protein 3D interaction fusion')
    parser.add_argument('--gimf_v21', action='store_true',
                        help='Use differentiable pocket selection and bounded geometry residuals')
    parser.add_argument('--gimf_v22', action='store_true',
                        help='Use a protected MFCLDTA prediction path with geometry residual correction')
    parser.add_argument('--gimf_v23', action='store_true',
                        help='Use frozen GIMF-v2.1 prediction with a tiny reliability calibrator')
    parser.add_argument('--gimf_v24', action='store_true',
                        help='Use metric-aligned low-capacity interaction correction')
    parser.add_argument('--gimf_v3', action='store_true',
                        help='Use selectively fine-tuned structure-interaction learning')
    parser.add_argument('--protein_geometry_path', type=str, default='',
                        help='Path to aligned protein 3D geometry .pt file')
    parser.add_argument('--geometry_tokens', type=int, default=16,
                        help='Number of sequence-aligned protein geometry region tokens')
    parser.add_argument('--pocket_tokens', type=int, default=8,
                        help='Number of drug-conditioned protein regions selected per pair')
    parser.add_argument('--soft_pocket_temperature', type=float, default=0.1,
                        help='Temperature of differentiable protein-region selection')
    parser.add_argument('--max_geometry_ratio', type=float, default=0.12,
                        help='Maximum geometry update norm relative to the base representation')
    parser.add_argument(
        '--disable_3d_geometry', action='store_true',
        help=(
            'Ablation mode: zero bounded geometry updates and '
            'structure-specific auxiliary losses.'
        )
    )
    parser.add_argument('--max_prediction_delta', type=float, default=1.0,
                        help='Maximum absolute prediction correction before confidence gating')
    parser.add_argument('--prediction_gate_bias', type=float, default=-3.0,
                        help='Initial bias of the scalar prediction correction gate')
    parser.add_argument('--residual_penalty_weight', type=float, default=0.0,
                        help='L2 penalty applied to the prediction-level residual correction')
    parser.add_argument('--optimizer_weight_decay', type=float, default=1e-4,
                        help='AdamW weight decay used by GIMF-v2.2')
    parser.add_argument('--backbone_lr_scale', type=float, default=0.0,
                        help='Learning-rate multiplier for the MFCLDTA architecture backbone; zero freezes it')
    parser.add_argument('--base_predictor_lr_scale', type=float, default=0.0,
                        help='Learning-rate multiplier for the protected MFCLDTA predictor; zero freezes it')
    parser.add_argument('--new_branch_lr_scale', type=float, default=1.0,
                        help='Learning-rate multiplier for geometry and residual parameters')
    parser.add_argument('--v22_base_architecture', type=str, default='',
                        help='MFCLDTA architecture checkpoint used to initialize GIMF-v2.2')
    parser.add_argument('--v22_base_predictor', type=str, default='',
                        help='MFCLDTA predictor checkpoint used to initialize the protected path')
    parser.add_argument('--v22_geometry_architecture', type=str, default='',
                        help='Optional GIMF-v2.1 architecture checkpoint supplying geometry projector weights')
    parser.add_argument('--v22_interaction_predictor', type=str, default='',
                        help='Optional GIMF-v2.1 predictor checkpoint supplying interaction weights')
    parser.add_argument('--v23_anchor_architecture', type=str, default='',
                        help='GIMF-v2.1 architecture checkpoint protected by GIMF-v2.3')
    parser.add_argument('--v23_anchor_predictor', type=str, default='',
                        help='GIMF-v2.1 predictor checkpoint protected by GIMF-v2.3')
    parser.add_argument('--v24_anchor_architecture', type=str, default='',
                        help='GIMF-v2.1 architecture checkpoint protected by GIMF-v2.4')
    parser.add_argument('--v24_anchor_predictor', type=str, default='',
                        help='GIMF-v2.1 predictor checkpoint protected by GIMF-v2.4')
    parser.add_argument('--v3_anchor_architecture', type=str, default='',
                        help='GIMF-v2.1 architecture checkpoint used to initialize GIMF-v3')
    parser.add_argument('--v3_anchor_predictor', type=str, default='',
                        help='GIMF-v2.1 predictor checkpoint used to initialize GIMF-v3')
    parser.add_argument('--structure_contrast_weight', type=float, default=0.01,
                        help='Weight of target sequence-geometry contrastive loss in GIMF-v3')
    parser.add_argument('--structure_contrast_temperature', type=float, default=0.15,
                        help='Temperature for GIMF-v3 sequence-geometry contrast')
    parser.add_argument('--pocket_entropy_weight', type=float, default=0.001,
                        help='Weight of differentiable sparse-pocket entropy loss')
    parser.add_argument('--anchor_parameter_weight', type=float, default=0.01,
                        help='Weight of L2-SP drift penalty from the GIMF-v2.1 anchor')
    parser.add_argument('--v3_projector_lr_scale', type=float, default=0.2,
                        help='Learning-rate multiplier for the protein geometry projector')
    parser.add_argument('--v3_geometry_lr_scale', type=float, default=1.0,
                        help='Learning-rate multiplier for pocket/geometry interaction parameters')
    parser.add_argument('--v3_output_lr_scale', type=float, default=0.5,
                        help='Learning-rate multiplier for the final affinity regression layer')
    parser.add_argument('--metric_head_dropout', type=float, default=0.15,
                        help='Dropout applied to frozen interaction features in GIMF-v2.4')
    parser.add_argument('--metric_rank_weight', type=float, default=0.05,
                        help='Weight of hard-pair logistic ranking loss in GIMF-v2.4')
    parser.add_argument('--metric_rm2_weight', type=float, default=0.05,
                        help='Weight of differentiable RM2 loss in GIMF-v2.4')
    parser.add_argument('--metric_rank_temperature', type=float, default=0.2,
                        help='Temperature of hard-pair logistic ranking loss')
    parser.add_argument('--metric_rank_min_gap', type=float, default=0.1,
                        help='Minimum affinity-label gap used by ranking pairs')
    parser.add_argument('--metric_hard_fraction', type=float, default=0.25,
                        help='Fraction of highest-loss ranking pairs retained')
    parser.add_argument('--metric_num_pairs', type=int, default=8192,
                        help='Number of candidate pairs sampled per batch')
    parser.add_argument('--attn_heads', type=int, default=4, help='Attention heads in cross-attention predictor')
    parser.add_argument('--num_graph_tokens', type=int, default=8,
                        help='Fixed graph token count per drug/target for cross-attention predictor')
    parser.add_argument('--ranking_loss', action='store_true', help='Use pairwise ranking loss')
    parser.add_argument('--rank_weight', type=float, default=0.1, help='Weight of pairwise ranking loss')
    parser.add_argument('--rank_margin', type=float, default=0.1, help='Margin of pairwise ranking loss')
    parser.add_argument('--rank_num_pairs', type=int, default=2048, help='Number of sampled pairs for ranking loss')
    parser.add_argument('--resume_architecture', type=str, default='',
                        help='Architecture checkpoint used to continue training')
    parser.add_argument('--resume_predictor', type=str, default='',
                        help='Predictor checkpoint used to continue training')
    parser.add_argument('--start_epoch', type=int, default=0,
                        help='Completed epoch count before resumed training')
    parser.add_argument('--eval_only', action='store_true',
                        help='Load checkpoints and run one diagnostic evaluation without training')
    parser.add_argument('--resume_state', type=str, default='',
                        help='Unified long-run state checkpoint used to resume training')
    parser.add_argument('--target_epoch', type=int, default=0,
                        help='Absolute final epoch; overrides num_epochs when positive')
    parser.add_argument('--checkpoint_interval', type=int, default=0,
                        help='Save a resumable state every N completed epochs; 0 disables it')
    parser.add_argument('--state_checkpoint_path', type=str, default='',
                        help='Optional path for the latest resumable training state')
    parser.add_argument('--evaluation_interval', type=int, default=1,
                        help='Evaluate validation data every N epochs')
    parser.add_argument('--early_stopping_patience', type=int, default=0,
                        help='Stop after this many validation checks without improvement; 0 disables it')
    parser.add_argument('--early_stopping_min_delta', type=float, default=0.0,
                        help='Minimum validation metric change counted as improvement')
    return parser.parse_args()


# initialize the dataset
class DTADataset(InMemoryDataset):
    def __init__(self, root='/tmp', transform=None, pre_transform=None, drug_ids=None, target_ids=None, y=None):
        super(DTADataset, self).__init__(root, transform, pre_transform)
        self.process(drug_ids, target_ids, y)

    @property
    def raw_file_names(self):
        pass

    @property
    def processed_file_names(self):
        pass

    def download(self):
        pass

    def _download(self):
        pass

    def _process(self):
        pass

    def process(self, drug_ids, target_ids, y):
        data_list = []
        for i in range(len(drug_ids)):
            DTA = DATA.Data(drug_id=torch.IntTensor([drug_ids[i]]), target_id=torch.IntTensor([target_ids[i]]), y=torch.FloatTensor([y[i]]))
            data_list.append(DTA)
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class MyData(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class GraphDataset(InMemoryDataset):
    def __init__(self, root='/tmp', transform=None, pre_transform=None, graphs_dict=None, dttype=None, seq = None):
        super(GraphDataset, self).__init__(root, transform, pre_transform)
        self.dttype = dttype
        self.process(graphs_dict, seq)

    @property
    def raw_file_names(self):
        pass

    @property
    def processed_file_names(self):
        pass

    def download(self):
        pass

    def _download(self):
        pass

    def _process(self):
        pass

    def process(self, graphs_dict, seq):
        data_list = []
        index = 0
        for key in graphs_dict:
            size, features, edge_index = graphs_dict[key]
            GCNData = DATA.Data(x=torch.Tensor(features), edge_index=torch.LongTensor(edge_index).transpose(1, 0),
                                seq_x = torch.unsqueeze(torch.Tensor(seq[index]),0) )
            GCNData.__setitem__(f'{self.dttype}_size', torch.LongTensor([size]))
            index += 1
            data_list.append(GCNData)
        print('data数据', len(data_list), data_list[0])
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class ProteinGeometryDataset(InMemoryDataset):
    def __init__(self, root='/tmp', transform=None, pre_transform=None, geometry_dict=None):
        super(ProteinGeometryDataset, self).__init__(root, transform, pre_transform)
        self.process(geometry_dict)

    @property
    def raw_file_names(self):
        pass

    @property
    def processed_file_names(self):
        pass

    def download(self):
        pass

    def _download(self):
        pass

    def _process(self):
        pass

    def process(self, geometry_dict):
        data_list = []
        for key, record in geometry_dict.items():
            if key == "P78527" and record.get("status") == "missing_geometry":
                # Shape-only padding for PyG batches. No coordinate is marked valid.
                n = record["length"]
                record = dict(pos=torch.zeros(n, 3), geometry_x=torch.zeros(n, 6),
                              coord_mask=torch.zeros(n, dtype=torch.bool), plddt=torch.zeros(n))
            geometry = DATA.Data(
                x=record["geometry_x"].float(),
                pos=record["pos"].float(),
                coord_mask=record["coord_mask"].bool(),
                plddt=record["plddt"].float()
            )
            geometry.__setitem__(
                "geometry_size", torch.LongTensor([int(record["pos"].shape[0])])
            )
            data_list.append(geometry)
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def linear_schedule(epoch, total_epochs, start, end):
    if total_epochs <= 1:
        return end
    progress = min(max((epoch - 1) / float(total_epochs - 1), 0.0), 1.0)
    return start + progress * (end - start)


def get_dynamic_cl_params(epoch, FLAGS):
    if not FLAGS.dynamic_cl:
        return FLAGS.tau, FLAGS.lam, FLAGS.ssl_weight

    total_epochs = max(FLAGS.warmup_epochs, 1)
    tau = linear_schedule(epoch, total_epochs, FLAGS.tau_start, FLAGS.tau_end)
    lam = linear_schedule(epoch, total_epochs, FLAGS.lam_start, FLAGS.lam_end)
    ssl_weight = linear_schedule(epoch, total_epochs, FLAGS.ssl_weight_start, FLAGS.ssl_weight_end)
    return tau, lam, ssl_weight


def pairwise_ranking_loss(pred, label, margin=0.1, num_pairs=2048):
    pred = pred.view(-1)
    label = label.view(-1)
    batch_size = pred.shape[0]
    if batch_size < 2:
        return pred.new_tensor(0.0)

    pair_count = min(num_pairs, batch_size * (batch_size - 1))
    idx_i = torch.randint(0, batch_size, (pair_count,), device=pred.device)
    idx_j = torch.randint(0, batch_size, (pair_count,), device=pred.device)
    valid = idx_i != idx_j
    idx_i = idx_i[valid]
    idx_j = idx_j[valid]
    if idx_i.numel() == 0:
        return pred.new_tensor(0.0)

    label_diff = label[idx_i] - label[idx_j]
    non_tie = torch.abs(label_diff) > 1e-8
    idx_i = idx_i[non_tie]
    idx_j = idx_j[non_tie]
    label_diff = label_diff[non_tie]
    if idx_i.numel() == 0:
        return pred.new_tensor(0.0)

    direction = torch.sign(label_diff)
    pred_diff = pred[idx_i] - pred[idx_j]
    return torch.relu(margin - direction * pred_diff).mean()


def hard_pairwise_logistic_loss(pred, label, temperature=0.2,
                                min_label_gap=0.1, hard_fraction=0.25,
                                num_pairs=8192):
    pred = pred.view(-1)
    label = label.view(-1)
    batch_size = pred.shape[0]
    if batch_size < 2:
        return pred.new_tensor(0.0)

    pair_count = min(num_pairs, batch_size * (batch_size - 1))
    idx_i = torch.randint(0, batch_size, (pair_count,), device=pred.device)
    idx_j = torch.randint(0, batch_size, (pair_count,), device=pred.device)
    label_diff = label[idx_i] - label[idx_j]
    valid = (idx_i != idx_j) & (torch.abs(label_diff) >= min_label_gap)
    if not torch.any(valid):
        return pred.new_tensor(0.0)

    idx_i = idx_i[valid]
    idx_j = idx_j[valid]
    direction = torch.sign(label_diff[valid])
    signed_prediction_gap = direction * (pred[idx_i] - pred[idx_j])
    pair_loss = F.softplus(
        -signed_prediction_gap / max(float(temperature), 1e-8)
    )
    hard_count = max(1, int(pair_loss.numel() * float(hard_fraction)))
    hard_count = min(hard_count, pair_loss.numel())
    return torch.topk(pair_loss, hard_count, largest=True).values.mean()


def differentiable_rm2_loss(pred, label, eps=1e-8):
    pred = pred.view(-1)
    label = label.view(-1)
    if pred.numel() < 2:
        zero = pred.new_tensor(0.0)
        return zero, zero

    pred_centered = pred - pred.mean()
    label_centered = label - label.mean()
    correlation_numerator = torch.sum(pred_centered * label_centered)
    correlation_denominator = (
        torch.sum(pred_centered.pow(2))
        * torch.sum(label_centered.pow(2))
    ).clamp(min=eps)
    r2 = correlation_numerator.pow(2) / correlation_denominator
    r2 = r2.clamp(min=0.0, max=1.0)

    slope = torch.sum(label * pred) / torch.sum(pred.pow(2)).clamp(min=eps)
    label_variance = torch.sum(label_centered.pow(2)).clamp(min=eps)
    r02 = 1.0 - torch.sum((label - slope * pred).pow(2)) / label_variance
    gap = (r2 - r02).clamp_min(0.0)
    # Preserve sqrt(0) = 0 without evaluating its infinite gradient.
    at_zero = gap == 0
    root = torch.sqrt(gap.masked_fill(at_zero, 1.0)).masked_fill(at_zero, 0.0)
    rm2 = r2 * (1.0 - root)
    return 1.0 - rm2, rm2.detach()


def train(architecture, predictor, device, train_loader, drug_graphs_DataLoader, target_graphs_DataLoader, LR, epoch, TRAIN_BATCH_SIZE,affinity_graph, drug_pos, target_pos, tau=None, lam=None, ssl_weight=1.0, drug_3d_graphs_DataLoader=None, ranking_loss=False, rank_weight=0.1, rank_margin=0.1, rank_num_pairs=2048, num_graph_tokens=8, protein_geometry_DataLoader=None, num_geometry_tokens=16, optimizer=None, residual_penalty_weight=0.0, metric_aligned_loss=False, metric_rank_weight=0.05, metric_rm2_weight=0.05, metric_rank_temperature=0.2, metric_rank_min_gap=0.1, metric_hard_fraction=0.25, metric_num_pairs=8192, structure_interaction_loss=False, structure_contrast_weight=0.01, pocket_entropy_weight=0.001, anchor_parameter_weight=0.01):
    print('Training on {} samples...'.format(len(train_loader.dataset)))
    architecture.train()
    predictor.train()
    if getattr(architecture, 'v22_backbone_frozen', False):
        architecture.eval()
        architecture.protein_geometry_projector.train()
    if getattr(predictor, 'v22_base_frozen', False):
        predictor.base_mlp.eval()
    if getattr(architecture, 'v23_anchor_frozen', False):
        architecture.eval()
    if getattr(predictor, 'v23_anchor_frozen', False):
        predictor.eval()
        predictor.calibration_head.train()
    if getattr(architecture, 'v24_anchor_frozen', False):
        architecture.eval()
    if getattr(predictor, 'v24_anchor_frozen', False):
        predictor.eval()
        predictor.metric_head.train()
    if getattr(architecture, 'v3_selective_finetune', False):
        architecture.eval()
    if getattr(predictor, 'v3_selective_finetune', False):
        # Keep dropout disabled so the structure-alignment signal is not
        # contaminated by two stochastic prediction paths.
        predictor.eval()
    if hasattr(architecture, "set_contrast_params"):
        architecture.set_contrast_params(tau=tau, lam=lam)
    LOG_INTERVAL = 10
    loss_fn = nn.MSELoss()
    if optimizer is None:
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, chain(architecture.parameters(), predictor.parameters())), lr=LR, weight_decay=0)
    drug_graph_batchs = list(map(lambda graph: graph.to(device), drug_graphs_DataLoader)) #DataBatch(x=[2180,78),edge_index=[2,7000],seq_x=(68,384),drug_size=(68),batch=[2180],ptr=(69) drug graphs
    drug_3d_graph_batchs = None
    if drug_3d_graphs_DataLoader is not None:
        drug_3d_graph_batchs = list(map(lambda graph: graph.to(device), drug_3d_graphs_DataLoader))
    target_graph_batchs = list(map(lambda graph: graph.to(device), target_graphs_DataLoader))#[DataBatch(x=[348715,54), edge_index=[2,2437717), seq_x=[442,768),target_size=[442),batch=[348715), ptr=[443))) target graphs
    protein_geometry_batchs = None
    if protein_geometry_DataLoader is not None:
        protein_geometry_batchs = list(
            map(lambda graph: graph.to(device), protein_geometry_DataLoader)
        )
    for batch_idx, data in enumerate(train_loader): #data:DataBatch:512

        optimizer.zero_grad()
        arch_output = architecture(affinity_graph.to(device), drug_graph_batchs,
                                   target_graph_batchs, drug_pos, target_pos,
                                   drug_3d_graph_batchs=drug_3d_graph_batchs,
                                   return_tokens=getattr(predictor, "requires_tokens", False),
                                   return_modalities=getattr(predictor, "requires_modalities", False),
                                   num_graph_tokens=num_graph_tokens,
                                   protein_geometry_batchs=protein_geometry_batchs,
                                   return_geometry=getattr(predictor, "requires_geometry", False),
                                   num_geometry_tokens=num_geometry_tokens)#[68,128],[442,128]
        if getattr(predictor, "requires_geometry", False):
            (ssl_loss, drug_embedding, target_embedding, drug_tokens, target_tokens,
             drug_modalities, target_modalities, geometry_tokens, geometry_positions,
             geometry_mask, geometry_confidence) = arch_output
            output, _ = predictor(
                data.to(device), drug_embedding, target_embedding,
                drug_tokens=drug_tokens, target_tokens=target_tokens,
                drug_modalities=drug_modalities, target_modalities=target_modalities,
                geometry_tokens=geometry_tokens, geometry_positions=geometry_positions,
                geometry_mask=geometry_mask, geometry_confidence=geometry_confidence
            )
        elif getattr(predictor, "requires_modalities", False):
            (ssl_loss, drug_embedding, target_embedding, drug_tokens, target_tokens,
             drug_modalities, target_modalities) = arch_output
            output, _ = predictor(data.to(device), drug_embedding, target_embedding,
                                  drug_tokens=drug_tokens, target_tokens=target_tokens,
                                  drug_modalities=drug_modalities, target_modalities=target_modalities)
        elif getattr(predictor, "requires_tokens", False):
            ssl_loss, drug_embedding, target_embedding, drug_tokens, target_tokens = arch_output
            output, _ = predictor(data.to(device), drug_embedding, target_embedding,
                                  drug_tokens=drug_tokens, target_tokens=target_tokens)
        else:
            ssl_loss, drug_embedding, target_embedding = arch_output
            output, _ = predictor(data.to(device), drug_embedding, target_embedding) #[512,1]
        labels = data.y.view(-1, 1).float().to(device)
        mse_loss = loss_fn(output, labels)
        rank_loss = output.new_tensor(0.0)
        if ranking_loss:
            rank_loss = pairwise_ranking_loss(output, labels, margin=rank_margin, num_pairs=rank_num_pairs)
        metric_rank_loss = output.new_tensor(0.0)
        metric_rm2_loss = output.new_tensor(0.0)
        batch_rm2 = output.new_tensor(0.0)
        if metric_aligned_loss:
            metric_rank_loss = hard_pairwise_logistic_loss(
                output, labels,
                temperature=metric_rank_temperature,
                min_label_gap=metric_rank_min_gap,
                hard_fraction=metric_hard_fraction,
                num_pairs=metric_num_pairs,
            )
            metric_rm2_loss, batch_rm2 = differentiable_rm2_loss(
                output, labels
            )
        residual_loss = output.new_tensor(0.0)
        prediction_delta = getattr(predictor, "last_prediction_delta", None)
        if residual_penalty_weight > 0 and prediction_delta is not None:
            residual_loss = prediction_delta.pow(2).mean()
        structure_contrast_loss = output.new_tensor(0.0)
        pocket_entropy_loss = output.new_tensor(0.0)
        anchor_parameter_loss = output.new_tensor(0.0)
        if structure_interaction_loss:
            structure_contrast_loss = getattr(
                predictor, 'last_structure_contrastive_loss', None
            )
            if structure_contrast_loss is None:
                raise RuntimeError(
                    'GIMF-v3 predictor did not produce a structure '
                    'contrastive loss'
                )
            pocket_entropy_loss = getattr(
                predictor, 'last_selection_entropy_loss', None
            )
            if pocket_entropy_loss is None:
                raise RuntimeError(
                    'GIMF-v3 predictor did not produce a pocket entropy loss'
                )
            anchor_parameter_loss = predictor.anchor_parameter_loss()
        loss = (
            mse_loss + ssl_weight * ssl_loss + rank_weight * rank_loss
            + metric_rank_weight * metric_rank_loss
            + metric_rm2_weight * metric_rm2_loss
            + residual_penalty_weight * residual_loss
            + structure_contrast_weight * structure_contrast_loss
            + pocket_entropy_weight * pocket_entropy_loss
            + anchor_parameter_weight * anchor_parameter_loss
        )
        loss.backward()
        optimizer.step()
        if batch_idx % LOG_INTERVAL == 0:
            print('Train epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tMSE: {:.6f}\tSSL: {:.6f}\tRank: {:.6f}\tMetricRank: {:.6f}\tRM2Loss: {:.6f}\tBatchRM2: {:.6f}\tResidual: {:.6f}\tStructureCL: {:.6f}\tPocketEntropy: {:.6f}\tAnchor: {:.6f}\ttau: {:.4f}\tlam: {:.4f}\tssl_w: {:.4f}'.format(
                epoch, batch_idx * TRAIN_BATCH_SIZE, len(train_loader.dataset), 100. * batch_idx / len(train_loader),
                loss.item(), mse_loss.item(), ssl_loss.item(), rank_loss.item(),
                metric_rank_loss.item(), metric_rm2_loss.item(), batch_rm2.item(),
                residual_loss.item(), structure_contrast_loss.item(),
                pocket_entropy_loss.item(), anchor_parameter_loss.item(),
                tau if tau is not None else -1, lam if lam is not None else -1, ssl_weight
            ))



def predicting(architecture, predictor, device, loader, drug_graphs_DataLoader, target_graphs_DataLoader,affinity_graph, drug_pos, target_pos, drug_3d_graphs_DataLoader=None, num_graph_tokens=8, protein_geometry_DataLoader=None, num_geometry_tokens=16):
    architecture.eval()
    predictor.eval()
    total_preds = torch.Tensor()
    total_labels = torch.Tensor()

    import os
    pocket_export_path = os.environ.get("GIMF_POCKET_EXPORT", "").strip()
    pocket_records = []
    if pocket_export_path and os.path.exists(pocket_export_path):
        raise FileExistsError(pocket_export_path)
    geometry_gate_values = []
    geometry_reliability_values = []
    geometry_update_ratios = []
    selection_entropy_values = []
    pocket_indices = []
    prediction_gate_values = []
    prediction_delta_values = []
    base_prediction_values = []
    structure_positive_values = []
    structure_negative_values = []
    print('Make prediction for {} samples...'.format(len(loader.dataset)))
    drug_graph_batchs = list(map(lambda graph: graph.to(device), drug_graphs_DataLoader))  # drug graphs
    drug_3d_graph_batchs = None
    if drug_3d_graphs_DataLoader is not None:
        drug_3d_graph_batchs = list(map(lambda graph: graph.to(device), drug_3d_graphs_DataLoader))
    target_graph_batchs = list(map(lambda graph: graph.to(device), target_graphs_DataLoader))  # target graphs
    protein_geometry_batchs = None
    if protein_geometry_DataLoader is not None:
        protein_geometry_batchs = list(
            map(lambda graph: graph.to(device), protein_geometry_DataLoader)
        )
    with torch.no_grad():
        for data in loader:
            arch_output = architecture(affinity_graph.to(device), drug_graph_batchs,
                                       target_graph_batchs, drug_pos, target_pos,
                                       drug_3d_graph_batchs=drug_3d_graph_batchs,
                                       return_tokens=getattr(predictor, "requires_tokens", False),
                                       return_modalities=getattr(predictor, "requires_modalities", False),
                                       num_graph_tokens=num_graph_tokens,
                                       protein_geometry_batchs=protein_geometry_batchs,
                                       return_geometry=getattr(predictor, "requires_geometry", False),
                                       num_geometry_tokens=num_geometry_tokens)
            if getattr(predictor, "requires_geometry", False):
                (_, drug_embedding, target_embedding, drug_tokens, target_tokens,
                 drug_modalities, target_modalities, geometry_tokens, geometry_positions,
                 geometry_mask, geometry_confidence) = arch_output
                output, _ = predictor(
                    data.to(device), drug_embedding, target_embedding,
                    drug_tokens=drug_tokens, target_tokens=target_tokens,
                    drug_modalities=drug_modalities, target_modalities=target_modalities,
                    geometry_tokens=geometry_tokens, geometry_positions=geometry_positions,
                    geometry_mask=geometry_mask, geometry_confidence=geometry_confidence
                )
            elif getattr(predictor, "requires_modalities", False):
                (_, drug_embedding, target_embedding, drug_tokens, target_tokens,
                 drug_modalities, target_modalities) = arch_output
                output, _ = predictor(data.to(device), drug_embedding, target_embedding,
                                      drug_tokens=drug_tokens, target_tokens=target_tokens,
                                      drug_modalities=drug_modalities, target_modalities=target_modalities)
            elif getattr(predictor, "requires_tokens", False):
                _, drug_embedding, target_embedding, drug_tokens, target_tokens = arch_output
                output, _ = predictor(data.to(device), drug_embedding, target_embedding,
                                      drug_tokens=drug_tokens, target_tokens=target_tokens)
            else:
                _, drug_embedding, target_embedding = arch_output
                output, _ = predictor(data.to(device), drug_embedding, target_embedding)
            if getattr(predictor, "requires_geometry", False) and predictor.last_pocket_mask.any():
                valid_rows = predictor.last_pocket_mask.any(dim=1)
                geometry_gate_values.append(
                    predictor.last_geometry_gate[valid_rows].float().cpu().reshape(-1)
                )
                geometry_reliability_values.append(
                    predictor.last_geometry_reliability[valid_rows].float().cpu().reshape(-1)
                )
                geometry_update_ratios.append(
                    predictor.last_geometry_update_ratio[valid_rows].float().cpu()
                )
                selection_entropy_values.append(
                    predictor.last_selection_entropy[valid_rows].float().cpu().reshape(-1)
                )
                pocket_indices.append(
                    predictor.last_pocket_indices[valid_rows].long().cpu().reshape(-1)
                )
            if getattr(predictor, "last_prediction_gate", None) is not None:
                prediction_gate_values.append(
                    predictor.last_prediction_gate.float().cpu().reshape(-1)
                )
                prediction_delta_values.append(
                    predictor.last_prediction_delta.float().cpu().reshape(-1)
                )
                base_prediction_values.append(
                    predictor.last_base_prediction.float().cpu().reshape(-1)
                )
            if getattr(
                    predictor, 'last_structure_positive_similarity', None
            ) is not None:
                structure_positive_values.append(
                    predictor.last_structure_positive_similarity.float().cpu().reshape(-1)
                )
                structure_negative_values.append(
                    predictor.last_structure_negative_similarity.float().cpu().reshape(-1)
                )

            if pocket_export_path:
                if not getattr(predictor, "soft_pocket", False):
                    raise RuntimeError("Export requires soft-pocket mode.")
                fields = {
                    "alpha": predictor.last_pocket_weights,
                    "positions": predictor.last_pocket_positions,
                    "confidence": predictor.last_pocket_confidence,
                    "mask": geometry_mask[data.target_id.long().view(-1)],
                    "top_regions": predictor.last_pocket_indices,
                    "gate": predictor.last_geometry_gate,
                    "reliability": predictor.last_geometry_reliability,
                }
                fields = {k: v.detach().cpu() for k, v in fields.items()}
                ids_d = data.drug_id.detach().cpu().view(-1).tolist()
                ids_t = data.target_id.detach().cpu().view(-1).tolist()
                labels = data.y.detach().cpu().view(-1).tolist()
                preds = output.detach().cpu().view(-1).tolist()
                for i in range(len(ids_d)):
                    row = {k: v[i].clone() for k, v in fields.items()}
                    row.update(drug_id=ids_d[i], target_id=ids_t[i],
                               label=labels[i], prediction=preds[i])
                    pocket_records.append(row)
            total_preds = torch.cat((total_preds, output.cpu()), 0)
            total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
    print('Prediction end')
    if geometry_gate_values:
        gate = torch.cat(geometry_gate_values)
        reliability = torch.cat(geometry_reliability_values)
        update_ratio = torch.cat(geometry_update_ratios, dim=0)
        selection_entropy = torch.cat(selection_entropy_values)
        selected = torch.cat(pocket_indices)
        selection_count = torch.bincount(
            selected, minlength=num_geometry_tokens
        )
        top_count, top_index = torch.topk(
            selection_count, min(5, selection_count.numel())
        )
        top_regions = ", ".join(
            f"{int(index)}:{int(count)}"
            for index, count in zip(top_index, top_count)
        )
        print(
            "Geometry gate mean/min/max: "
            f"{gate.mean().item():.6f}/"
            f"{gate.min().item():.6f}/"
            f"{gate.max().item():.6f}"
        )
        print(
            "Geometry reliability mean/min/max: "
            f"{reliability.mean().item():.6f}/"
            f"{reliability.min().item():.6f}/"
            f"{reliability.max().item():.6f}"
        )
        print(
            "Geometry update ratio drug/target mean: "
            f"{update_ratio[:, 0].mean().item():.6f}/"
            f"{update_ratio[:, 1].mean().item():.6f}"
        )
        print(
            "Pocket selection normalized entropy mean/min/max: "
            f"{selection_entropy.mean().item():.6f}/"
            f"{selection_entropy.min().item():.6f}/"
            f"{selection_entropy.max().item():.6f}"
        )
        print(
            "Pocket selection active regions: "
            f"{int((selection_count > 0).sum())}/{num_geometry_tokens}"
        )
        print("Pocket selection top regions:", top_regions)
    if prediction_gate_values:
        prediction_gate = torch.cat(prediction_gate_values)
        prediction_delta = torch.cat(prediction_delta_values)
        base_prediction = torch.cat(base_prediction_values)
        relative_delta = (
            prediction_delta.abs().mean()
            / base_prediction.abs().mean().clamp_min(1e-8)
        )
        print(
            "Prediction residual gate mean/min/max: "
            f"{prediction_gate.mean().item():.6f}/"
            f"{prediction_gate.min().item():.6f}/"
            f"{prediction_gate.max().item():.6f}"
        )
        print(
            "Prediction correction abs mean/max: "
            f"{prediction_delta.abs().mean().item():.6f}/"
            f"{prediction_delta.abs().max().item():.6f}"
        )
        print(
            "Prediction correction/base ratio: "
            f"{relative_delta.item():.6f}"
        )
    if structure_positive_values:
        positive_similarity = torch.cat(structure_positive_values)
        negative_similarity = torch.cat(structure_negative_values)
        print(
            "Sequence-geometry similarity positive/negative/gap: "
            f"{positive_similarity.mean().item():.6f}/"
            f"{negative_similarity.mean().item():.6f}/"
            f"{(positive_similarity.mean() - negative_similarity.mean()).item():.6f}"
        )

    if pocket_export_path:
        if len(pocket_records) != len(loader.dataset):
            raise RuntimeError("Export sample count mismatch.")
        os.makedirs(os.path.dirname(os.path.abspath(pocket_export_path)), exist_ok=True)
        with open(pocket_export_path, "xb") as handle:
            torch.save({"num_geometry_tokens": num_geometry_tokens,
                        "records": pocket_records}, handle)
        print("Saved pocket records:", len(pocket_records), pocket_export_path)
    return total_labels.numpy().flatten(), total_preds.numpy().flatten()


def getLinkEmbeddings(architecture, predictor, device, loader, drug_graphs_DataLoader, target_graphs_DataLoader, affinity_graph, drug_map=None, drug_map_weight=None, target_map=None, target_map_weight=None):
    architecture.eval()
    predictor.eval()
    affinity_graph.to(device)  # affinity graph
    drug_graph_batchs = list(map(lambda graph: graph.to(device), drug_graphs_DataLoader))  # drug graphs
    target_graph_batchs = list(map(lambda graph: graph.to(device), target_graphs_DataLoader))  # target graphs
    with torch.no_grad():
        link_embeddings_batch_list = []
        for data in loader:
            drug_embedding, target_embedding = architecture(
                affinity_graph, drug_graph_batchs, target_graph_batchs,
                drug_map=drug_map, drug_map_weight=drug_map_weight, target_map=target_map, target_map_weight=target_map_weight
            )
            _, link_embeddings_batch = predictor(data.to(device), drug_embedding, target_embedding)
            link_embeddings_batch_list.append(link_embeddings_batch.cpu().numpy())
    link_embeddings = np.concatenate(link_embeddings_batch_list, axis=0)
    return link_embeddings


def getEmbeddings(architecture, device, drug_graphs_DataLoader, target_graphs_DataLoader, affinity_graph):
    architecture.eval()
    affinity_graph.to(device)  # affinity graph
    drug_graph_batchs = list(map(lambda graph: graph.to(device), drug_graphs_DataLoader))  # drug graphs
    target_graph_batchs = list(map(lambda graph: graph.to(device), target_graphs_DataLoader))  # target graphs
    with torch.no_grad():
        drug_embedding, target_embedding = architecture(affinity_graph, drug_graph_batchs, target_graph_batchs)
    return drug_embedding.cpu().numpy(), target_embedding.cpu().numpy()



def collate(data_list):
    batch = Batch.from_data_list(data_list)
    return batch


def read_data(dataset):
    dataset_path = 'data/' + dataset + '/'
    affinity = pickle.load(open(dataset_path + 'affinities', 'rb'), encoding='latin1')
    if dataset == 'davis':
        affinity = [-np.log10(y / 1e9) for y in affinity]   #对亲和性数据取负对数-log10，并除以1e9
    affinity = np.asarray(affinity)
    return affinity

def setup_seed(seed):
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def minMaxNormalize(Y, Y_min=None, Y_max=None):
    if Y_min is None:
        Y_min = np.min(Y)
    if Y_max is None:
        Y_max = np.max(Y)
    normalize_Y = (Y - Y_min) / (Y_max - Y_min)
    return normalize_Y


def denseAffinityRefine(adj, k):
    refine_adj = np.zeros_like(adj)
    indexs1 = np.tile(np.expand_dims(np.arange(adj.shape[0]), 0), (k, 1)).transpose()
    indexs2 = np.argpartition(adj, -k, 1)[:, -k:]
    refine_adj[indexs1, indexs2] = adj[indexs1, indexs2]
    return refine_adj
