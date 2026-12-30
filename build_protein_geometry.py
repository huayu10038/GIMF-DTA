#!/usr/bin/env python3
"""Build sequence-aligned protein geometry tensors for GIMF-DTA v2."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree


THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
}

SUMMARY_FIELDS = [
    "target_index",
    "target_id",
    "status",
    "model_id",
    "target_length",
    "pdb_residues",
    "mapped_residues",
    "target_coverage",
    "identity",
    "mismatches",
    "mean_plddt",
    "high_confidence_fraction",
]


@dataclass
class MappingMetrics:
    mapping: np.ndarray
    identity: float
    target_coverage: float
    model_coverage: float
    matches: int
    mismatches: int


def clean_sequence(sequence: str) -> str:
    return "".join(character for character in sequence.upper() if character.isalpha())


def build_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.5
    return aligner


def map_sequences(
    target_sequence: str,
    model_sequence: str,
    aligner: PairwiseAligner,
) -> MappingMetrics:
    target_sequence = clean_sequence(target_sequence)
    model_sequence = clean_sequence(model_sequence)
    mapping = np.full(len(target_sequence), -1, dtype=np.int64)

    if target_sequence == model_sequence:
        mapping[:] = np.arange(len(target_sequence), dtype=np.int64)
        return MappingMetrics(
            mapping=mapping,
            identity=1.0,
            target_coverage=1.0,
            model_coverage=1.0,
            matches=len(target_sequence),
            mismatches=0,
        )

    alignments = aligner.align(target_sequence, model_sequence)
    try:
        alignment = alignments[0]
    except IndexError as error:
        raise ValueError("No sequence alignment was found") from error

    coordinates = np.asarray(alignment.coordinates)
    matches = 0
    mismatches = 0
    mapped = 0

    for segment in range(coordinates.shape[1] - 1):
        target_start = int(coordinates[0, segment])
        target_end = int(coordinates[0, segment + 1])
        model_start = int(coordinates[1, segment])
        model_end = int(coordinates[1, segment + 1])

        target_delta = target_end - target_start
        model_delta = model_end - model_start
        if target_delta <= 0 or model_delta <= 0:
            continue

        diagonal_length = min(target_delta, model_delta)
        for offset in range(diagonal_length):
            target_index = target_start + offset
            model_index = model_start + offset
            mapping[target_index] = model_index
            mapped += 1
            if target_sequence[target_index] == model_sequence[model_index]:
                matches += 1
            else:
                mismatches += 1

    identity = matches / mapped if mapped else 0.0
    target_coverage = mapped / len(target_sequence) if target_sequence else 0.0
    model_coverage = mapped / len(model_sequence) if model_sequence else 0.0
    return MappingMetrics(
        mapping=mapping,
        identity=identity,
        target_coverage=target_coverage,
        model_coverage=model_coverage,
        matches=matches,
        mismatches=mismatches,
    )


def parse_alphafold_pdb(path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    model = next(structure.get_models())

    sequences = []
    coordinates = []
    plddt = []

    for chain in model:
        for residue in chain:
            if residue.id[0] != " " or "CA" not in residue:
                continue
            amino_acid = THREE_TO_ONE.get(residue.resname)
            if amino_acid is None:
                continue
            ca_atom = residue["CA"]
            sequences.append(amino_acid)
            coordinates.append(np.asarray(ca_atom.coord, dtype=np.float32))
            plddt.append(float(ca_atom.bfactor) / 100.0)

    if not sequences:
        raise ValueError(f"No standard residues with CA atoms found in {path}")

    return (
        "".join(sequences),
        np.asarray(coordinates, dtype=np.float32),
        np.asarray(plddt, dtype=np.float32),
    )


def local_geometry_descriptors(
    coordinates: np.ndarray,
    valid_mask: np.ndarray,
    cutoff: float,
    nearest_neighbors: int,
) -> tuple[np.ndarray, np.ndarray]:
    density = np.zeros(len(coordinates), dtype=np.float32)
    mean_distance = np.zeros(len(coordinates), dtype=np.float32)
    valid_indices = np.flatnonzero(valid_mask)

    if len(valid_indices) <= 1:
        return density, mean_distance

    valid_coordinates = coordinates[valid_indices]
    tree = cKDTree(valid_coordinates)
    neighborhoods = tree.query_ball_point(valid_coordinates, r=cutoff)

    for local_index, neighbors in enumerate(neighborhoods):
        neighbors = [index for index in neighbors if index != local_index]
        target_index = valid_indices[local_index]
        density[target_index] = min(len(neighbors), 32) / 32.0

        if not neighbors:
            continue
        distances = np.linalg.norm(
            valid_coordinates[neighbors] - valid_coordinates[local_index],
            axis=1,
        )
        distances.sort()
        selected = distances[:nearest_neighbors]
        mean_distance[target_index] = float(selected.mean()) / cutoff

    return density, mean_distance


def build_geometry_record(
    target_sequence: str,
    model_sequence: str,
    model_coordinates: np.ndarray,
    model_plddt: np.ndarray,
    status: str,
    model_id: str,
    cutoff: float,
    nearest_neighbors: int,
    min_identity: float,
    min_coverage: float,
    aligner: PairwiseAligner,
) -> tuple[dict[str, object], MappingMetrics]:
    metrics = map_sequences(target_sequence, model_sequence, aligner)
    status_min_coverage = 0.70 if status == "accepted_partial" else min_coverage

    if metrics.identity < min_identity:
        raise ValueError(
            f"identity {metrics.identity:.4f} is below {min_identity:.4f}"
        )
    if metrics.target_coverage < status_min_coverage:
        raise ValueError(
            f"coverage {metrics.target_coverage:.4f} is below "
            f"{status_min_coverage:.4f}"
        )

    length = len(target_sequence)
    positions = np.zeros((length, 3), dtype=np.float32)
    coordinate_mask = metrics.mapping >= 0
    plddt = np.zeros(length, dtype=np.float32)
    mismatch_mask = np.zeros(length, dtype=np.float32)

    for target_index, model_index in enumerate(metrics.mapping):
        if model_index < 0:
            continue
        positions[target_index] = model_coordinates[model_index]
        plddt[target_index] = model_plddt[model_index]
        mismatch_mask[target_index] = float(
            target_sequence[target_index] != model_sequence[model_index]
        )

    if coordinate_mask.any():
        center = positions[coordinate_mask].mean(axis=0, keepdims=True)
        positions[coordinate_mask] -= center

    density, mean_distance = local_geometry_descriptors(
        positions,
        coordinate_mask,
        cutoff=cutoff,
        nearest_neighbors=nearest_neighbors,
    )

    if length > 1:
        normalized_position = np.arange(length, dtype=np.float32) / (length - 1)
    else:
        normalized_position = np.zeros(length, dtype=np.float32)

    geometry_x = np.stack(
        (
            plddt,
            coordinate_mask.astype(np.float32),
            normalized_position,
            density,
            mean_distance,
            mismatch_mask,
        ),
        axis=1,
    )

    record = {
        "pos": torch.from_numpy(positions),
        "geometry_x": torch.from_numpy(geometry_x),
        "coord_mask": torch.from_numpy(coordinate_mask),
        "plddt": torch.from_numpy(plddt),
        "local_density": torch.from_numpy(density),
        "mean_neighbor_distance": torch.from_numpy(mean_distance),
        "mismatch_mask": torch.from_numpy(mismatch_mask.astype(bool)),
        "model_residue_index": torch.from_numpy(metrics.mapping),
        "target_size": torch.tensor([length], dtype=torch.long),
        "model_id": model_id,
        "status": status,
        "alignment_identity": float(metrics.identity),
        "alignment_target_coverage": float(metrics.target_coverage),
        "alignment_model_coverage": float(metrics.model_coverage),
    }
    return record, metrics


def load_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    return rows, fields


def select_indices(total: int, indices: str, limit: int | None) -> list[int]:
    if indices:
        selected = []
        for text in indices.split(","):
            text = text.strip()
            if not text:
                continue
            index = int(text)
            if index < 0 or index >= total:
                raise ValueError(f"Index {index} is outside 0..{total - 1}")
            selected.append(index)
        return selected
    values = list(range(total))
    return values[:limit] if limit is not None else values


def validate_inputs(
    targets: OrderedDict[str, str],
    manifest_rows: list[dict[str, str]],
) -> None:
    if len(targets) != len(manifest_rows):
        raise ValueError(
            f"Target count {len(targets)} does not match manifest "
            f"count {len(manifest_rows)}"
        )

    target_names = list(targets)
    manifest_names = [row["target_id"] for row in manifest_rows]
    if target_names != manifest_names:
        raise ValueError("Target order does not match final manifest order")


def build(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root).resolve()
    targets_path = data_root / args.dataset / "targets.txt"
    manifest_path = Path(args.manifest).resolve()
    raw_dir = Path(args.raw_dir).resolve()

    targets = json.loads(
        targets_path.read_text(encoding="utf-8"),
        object_pairs_hook=OrderedDict,
    )
    manifest_rows, _ = load_manifest(manifest_path)
    validate_inputs(targets, manifest_rows)

    indices = select_indices(len(targets), args.indices, args.limit)
    suffix = "pilot" if args.indices or args.limit is not None else "full"
    output_path = (
        Path(args.output).resolve()
        if args.output
        else data_root / args.dataset / f"protein_3d_geometry_{suffix}.pt"
    )
    summary_path = (
        Path(args.summary).resolve()
        if args.summary
        else output_path.with_suffix(".tsv")
    )

    aligner = build_aligner()
    parser_cache: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    geometry = OrderedDict()
    summaries = []
    failures = []

    target_items = list(targets.items())
    print(
        f"Building geometry for {len(indices)} of {len(targets)} "
        f"{args.dataset.upper()} targets..."
    )

    for position, target_index in enumerate(indices, start=1):
        target_id, target_sequence = target_items[target_index]
        target_sequence = clean_sequence(target_sequence)
        manifest_row = manifest_rows[target_index]
        model_id = manifest_row.get("model_id", "")
        status = manifest_row.get("status", "")
        pdb_path = raw_dir / f"{model_id}.pdb"

        try:
            if not model_id:
                raise ValueError("manifest has no model_id")
            if not pdb_path.exists():
                raise FileNotFoundError(f"PDB not found: {pdb_path}")

            if model_id not in parser_cache:
                parser_cache[model_id] = parse_alphafold_pdb(pdb_path)
            model_sequence, model_coordinates, model_plddt = parser_cache[model_id]

            record, metrics = build_geometry_record(
                target_sequence=target_sequence,
                model_sequence=model_sequence,
                model_coordinates=model_coordinates,
                model_plddt=model_plddt,
                status=status,
                model_id=model_id,
                cutoff=args.cutoff,
                nearest_neighbors=args.nearest_neighbors,
                min_identity=args.min_identity,
                min_coverage=args.min_coverage,
                aligner=aligner,
            )
            geometry[target_id] = record

            mapped_mask = record["coord_mask"].numpy()
            mapped_plddt = record["plddt"].numpy()[mapped_mask]
            mean_plddt = float(mapped_plddt.mean()) if len(mapped_plddt) else 0.0
            high_confidence = (
                float((mapped_plddt >= args.high_confidence).mean())
                if len(mapped_plddt)
                else 0.0
            )
            summaries.append(
                {
                    "target_index": target_index,
                    "target_id": target_id,
                    "status": status,
                    "model_id": model_id,
                    "target_length": len(target_sequence),
                    "pdb_residues": len(model_sequence),
                    "mapped_residues": int(mapped_mask.sum()),
                    "target_coverage": f"{metrics.target_coverage:.6f}",
                    "identity": f"{metrics.identity:.6f}",
                    "mismatches": metrics.mismatches,
                    "mean_plddt": f"{mean_plddt:.6f}",
                    "high_confidence_fraction": f"{high_confidence:.6f}",
                }
            )
            print(
                f"[{position}/{len(indices)}] {target_index} {target_id}: "
                f"mapped={int(mapped_mask.sum())}/{len(target_sequence)} "
                f"id={metrics.identity:.4f} mean_pLDDT={mean_plddt:.4f}"
            )
        except (FileNotFoundError, ValueError, KeyError, IndexError) as error:
            failures.append((target_id, str(error)))
            print(
                f"[{position}/{len(indices)}] {target_index} {target_id}: "
                f"FAILED - {error}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if failures:
        for target_id, message in failures:
            print(f"FAILED: {target_id}: {message}", file=sys.stderr)
        print("Incomplete geometry; output not replaced.", file=sys.stderr)
        return 1
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(geometry, temporary)
    temporary.replace(output_path)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=SUMMARY_FIELDS,
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(summaries)

    status_counts = Counter(summary["status"] for summary in summaries)
    output_size = output_path.stat().st_size / (1024 * 1024)
    print("\nGeometry build complete")
    print("Output:", output_path)
    print("Summary:", summary_path)
    print("Successful targets:", len(geometry))
    print("Failed targets:", len(failures))
    print("Status counts:", dict(status_counts))
    print(f"Output size: {output_size:.2f} MB")

    for target_id, message in failures[:20]:
        print(" -", target_id, message)
    return 1 if failures else 0


def inspect(args: argparse.Namespace) -> int:
    path = Path(args.geometry).resolve()
    geometry = torch.load(path, map_location="cpu")
    if not isinstance(geometry, dict):
        raise ValueError("Geometry file must contain a dictionary")

    lengths = []
    coverages = []
    identities = []
    for target_id, record in geometry.items():
        length = int(record["target_size"].item())
        if record["pos"].shape != (length, 3):
            raise ValueError(f"{target_id}: invalid pos shape")
        if record["geometry_x"].shape != (length, 6):
            raise ValueError(f"{target_id}: invalid geometry_x shape")
        if record["coord_mask"].shape != (length,):
            raise ValueError(f"{target_id}: invalid coord_mask shape")
        if not torch.isfinite(record["pos"]).all():
            raise ValueError(f"{target_id}: non-finite coordinates")
        if not torch.isfinite(record["geometry_x"]).all():
            raise ValueError(f"{target_id}: non-finite geometry features")
        lengths.append(length)
        coverages.append(float(record["alignment_target_coverage"]))
        identities.append(float(record["alignment_identity"]))

    print("Geometry file:", path)
    print("Targets:", len(geometry))
    if lengths:
        print("Length min/median/max:", min(lengths), float(np.median(lengths)), max(lengths))
        print("Coverage min/mean:", min(coverages), float(np.mean(coverages)))
        print("Identity min/mean:", min(identities), float(np.mean(identities)))
    print("Validation: PASSED")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Align AlphaFold coordinates to MFCLDTA target sequences and "
            "build compact residue-level geometry tensors."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--dataset", choices=("davis", "kiba"), required=True)
    build_parser.add_argument("--data-root", default="data")
    build_parser.add_argument("--manifest", required=True)
    build_parser.add_argument(
        "--raw-dir",
        default="data/protein_structures/raw",
    )
    build_parser.add_argument("--indices", default="")
    build_parser.add_argument("--limit", type=int, default=None)
    build_parser.add_argument("--output", default="")
    build_parser.add_argument("--summary", default="")
    build_parser.add_argument("--cutoff", type=float, default=10.0)
    build_parser.add_argument("--nearest-neighbors", type=int, default=8)
    build_parser.add_argument("--min-identity", type=float, default=0.97)
    build_parser.add_argument("--min-coverage", type=float, default=0.90)
    build_parser.add_argument("--high-confidence", type=float, default=0.70)
    build_parser.set_defaults(handler=build)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--geometry", required=True)
    inspect_parser.set_defaults(handler=inspect)
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    try:
        return int(args.handler(args))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    sys.exit(main())
