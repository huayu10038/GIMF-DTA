import os
from collections import OrderedDict

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from GraphInput import atom_features


def _normalize_coords(coords):
    coords = coords - coords.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(coords, axis=1).max()
    if scale < 1e-6:
        return coords
    return coords / scale


def _mol_from_smiles_with_3d(smile, seed=2026):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return None

    mol = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
    if status != 0:
        status = AllChem.EmbedMolecule(mol, randomSeed=seed + 17, useRandomCoords=True)
    if status != 0:
        return None

    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass

    return Chem.RemoveHs(mol)


def smile_to_3d_graph(smile, distance_cutoff=4.5):
    mol = _mol_from_smiles_with_3d(smile)
    if mol is None:
        raise ValueError("RDKit failed to generate 3D conformer")

    num_atoms = mol.GetNumAtoms()
    conf = mol.GetConformer()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(num_atoms)],
        dtype=np.float32,
    )
    coords = _normalize_coords(coords)

    features = []
    for atom in mol.GetAtoms():
        feature = atom_features(atom)
        features.append(np.concatenate((feature / sum(feature), coords[atom.GetIdx()]), axis=0))

    edge_set = set()
    for i in range(num_atoms):
        edge_set.add((i, i))

    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        edge_set.add((begin, end))
        edge_set.add((end, begin))

    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    rows, cols = np.where(distances <= distance_cutoff)
    for row, col in zip(rows, cols):
        edge_set.add((int(row), int(col)))

    edge_index = [list(edge) for edge in sorted(edge_set)]
    return num_atoms, features, edge_index


def getDrug3DGraph(ligands, distance_cutoff=4.5):
    print("create drug 3D graph ...")
    graph_dict = OrderedDict()
    failed = []

    for drug_key in ligands.keys():
        try:
            canonical_smile = Chem.MolToSmiles(Chem.MolFromSmiles(ligands[drug_key]), isomericSmiles=True)
            graph_dict[drug_key] = smile_to_3d_graph(canonical_smile, distance_cutoff=distance_cutoff)
        except Exception as exc:
            failed.append((drug_key, str(exc)))

    if failed:
        failed_keys = ", ".join([item[0] for item in failed[:5]])
        raise RuntimeError(f"failed to build 3D graph for {len(failed)} drugs, examples: {failed_keys}")

    print("effective drug 3D graphs:", len(graph_dict))
    return graph_dict


def load_or_create_drug_3d_graph(dataset, distance_cutoff=4.5):
    import json
    import torch

    graph_path = f"data/{dataset}/drug_3d_graph.pt"
    if os.path.exists(graph_path):
        return torch.load(graph_path)

    ligands = json.load(open(f"data/{dataset}/drugs.txt"), object_pairs_hook=OrderedDict)
    graph_dict = getDrug3DGraph(ligands, distance_cutoff=distance_cutoff)
    torch.save(graph_dict, graph_path)
    return graph_dict
