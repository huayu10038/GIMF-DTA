#!/usr/bin/env python3
"""Audit and download AlphaFold structures for MFCLDTA Davis/KIBA targets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from Bio.Align import PairwiseAligner


ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
UNIPROT_ENTRY_API = "https://rest.uniprot.org/uniprotkb/{accession}.json"
UNIPROT_SEARCH_API = (
    "https://rest.uniprot.org/uniprotkb/search?query={query}"
    "&format=json&fields=accession,id,gene_names,sequence,reviewed&size=20"
)
USER_AGENT = "GIMF-DTA-structure-preparation/1.0"
MANIFEST_FIELDS = [
    "dataset",
    "target_index",
    "target_id",
    "sequence_length",
    "seed_accession",
    "selected_accession",
    "model_id",
    "model_sequence_length",
    "identity",
    "target_coverage",
    "model_coverage",
    "status",
    "pdb_url",
    "notes",
]


@dataclass
class AlignmentMetrics:
    identity: float
    target_coverage: float
    model_coverage: float
    aligned_residues: int
    matches: int

    @property
    def rank(self) -> tuple[float, float, float, int]:
        return (
            self.identity * self.target_coverage,
            self.target_coverage,
            self.identity,
            self.matches,
        )


@dataclass
class AuditRecord:
    dataset: str
    target_index: int
    target_id: str
    sequence_length: int
    seed_accession: str
    selected_accession: str = ""
    model_id: str = ""
    model_sequence_length: int = 0
    identity: float = 0.0
    target_coverage: float = 0.0
    model_coverage: float = 0.0
    status: str = "unresolved"
    pdb_url: str = ""
    notes: str = ""

    def to_row(self) -> dict[str, object]:
        row = asdict(self)
        for key in ("identity", "target_coverage", "model_coverage"):
            row[key] = f"{row[key]:.6f}"
        return row


class CachedHttpClient:
    def __init__(
        self,
        cache_root: Path,
        retries: int = 3,
        timeout: int = 30,
        sleep_seconds: float = 0.15,
    ) -> None:
        self.cache_root = cache_root
        self.retries = retries
        self.timeout = timeout
        self.sleep_seconds = sleep_seconds
        self.cache_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _cache_name(url: str) -> str:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return f"{digest}.json"

    def get_json(self, url: str, cache_group: str) -> tuple[object | None, str]:
        cache_dir = self.cache_root / cache_group
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / self._cache_name(url)
        missing_path = cache_path.with_suffix(".missing")

        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8")), "cache"
            except (OSError, json.JSONDecodeError):
                cache_path.unlink(missing_ok=True)

        if missing_path.exists():
            return None, "cached_missing"

        last_error = ""
        for attempt in range(1, self.retries + 1):
            request = Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                },
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    payload = response.read().decode("utf-8")
                data = json.loads(payload)
                cache_path.write_text(
                    json.dumps(data, ensure_ascii=True, indent=2),
                    encoding="utf-8",
                )
                time.sleep(self.sleep_seconds)
                return data, "network"
            except HTTPError as error:
                last_error = f"HTTP {error.code}"
                if error.code == 404:
                    missing_path.write_text(url + "\n", encoding="utf-8")
                    return None, last_error
                if error.code not in (408, 429, 500, 502, 503, 504):
                    return None, last_error
            except (URLError, TimeoutError, json.JSONDecodeError) as error:
                last_error = f"{type(error).__name__}: {error}"

            if attempt < self.retries:
                time.sleep(max(1.0, self.sleep_seconds) * attempt)

        return None, last_error or "request_failed"


def clean_sequence(sequence: str) -> str:
    return re.sub(r"[^A-Za-z]", "", sequence).upper()


def target_gene_hint(target_id: str) -> str:
    name = re.sub(r"\([^)]*\)", "", target_id)
    if name.endswith("p") and not name.endswith("P"):
        name = name[:-1]
    name = re.split(r"-(?:cyclin|KinDom)", name, maxsplit=1)[0]
    aliases = {
        "ARK5": "NUAK1",
        "ASK1": "MAP3K5",
        "ASK2": "MAP3K6",
        "BIKE": "BMP2K",
        "BRK": "PTK6",
        "CTK": "MATK",
        "DCAMKL1": "DCLK1",
        "DCAMKL2": "DCLK2",
        "DCAMKL3": "DCLK3",
        "DMPK2": "CDC42BPG",
        "DRAK1": "STK17A",
        "DRAK2": "STK17B",
        "ERK1": "MAPK3",
        "ERK2": "MAPK1",
        "ERK3": "MAPK6",
        "ERK4": "MAPK4",
        "ERK5": "MAPK7",
        "ERK8": "MAPK15",
        "FAK": "PTK2",
        "IKK-alpha": "CHUK",
        "IKK-beta": "IKBKB",
        "IKK-epsilon": "IKBKE",
        "LKB1": "STK11",
        "MEK1": "MAP2K1",
        "MEK2": "MAP2K2",
        "MEK3": "MAP2K3",
        "MEK4": "MAP2K4",
        "MEK5": "MAP2K5",
        "MEK6": "MAP2K6",
        "MKK7": "MAP2K7",
        "MLK1": "MAP3K9",
        "MLK2": "MAP3K10",
        "MLK3": "MAP3K11",
        "MST1": "STK4",
        "MST2": "STK3",
        "MST3": "STK24",
        "MST4": "STK26",
        "NDR1": "STK38",
        "NDR2": "STK38L",
        "OSR1": "OXSR1",
        "PCTK1": "CDK16",
        "PCTK2": "CDK17",
        "PCTK3": "CDK18",
        "PDPK1": "PDPK1",
        "PFTAIRE2": "CDK15",
        "PFTK1": "CDK14",
        "PKAC-alpha": "PRKACA",
        "PKAC-beta": "PRKACB",
        "PFTAIRE2": "CDK15",
        "QSK": "SIK3",
        "RAF1": "RAF1",
        "S6K1": "RPS6KB1",
        "SIK": "SIK1",
        "SNARK": "NUAK2",
        "TAK1": "MAP3K7",
        "TIE2": "TEK",
        "TRKA": "NTRK1",
        "TRKB": "NTRK2",
        "TRKC": "NTRK3",
        "VEGFR2": "KDR",
        "YSK1": "STK25",
        "YSK4": "MAP3K19",
        "ZAK": "MAP3K20",
    }
    return aliases.get(name, name)


def build_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.5
    return aligner


def alignment_metrics(
    target_sequence: str,
    model_sequence: str,
    aligner: PairwiseAligner,
) -> AlignmentMetrics:
    target_sequence = clean_sequence(target_sequence)
    model_sequence = clean_sequence(model_sequence)

    if not target_sequence or not model_sequence:
        return AlignmentMetrics(0.0, 0.0, 0.0, 0, 0)

    if target_sequence == model_sequence:
        length = len(target_sequence)
        return AlignmentMetrics(1.0, 1.0, 1.0, length, length)

    alignments = aligner.align(target_sequence, model_sequence)
    if len(alignments) == 0:
        return AlignmentMetrics(0.0, 0.0, 0.0, 0, 0)

    alignment = alignments[0]
    target_blocks, model_blocks = alignment.aligned
    aligned = 0
    matches = 0

    for (target_start, target_end), (model_start, model_end) in zip(
        target_blocks,
        model_blocks,
    ):
        target_block = target_sequence[target_start:target_end]
        model_block = model_sequence[model_start:model_end]
        block_length = min(len(target_block), len(model_block))
        aligned += block_length
        matches += sum(
            target_block[index] == model_block[index]
            for index in range(block_length)
        )

    if aligned == 0:
        return AlignmentMetrics(0.0, 0.0, 0.0, 0, 0)

    return AlignmentMetrics(
        identity=matches / aligned,
        target_coverage=aligned / len(target_sequence),
        model_coverage=aligned / len(model_sequence),
        aligned_residues=aligned,
        matches=matches,
    )


def load_targets(data_root: Path, dataset: str) -> list[tuple[str, str]]:
    path = data_root / dataset / "targets.txt"
    if not path.exists():
        raise FileNotFoundError(f"Target file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [(str(key), clean_sequence(str(value))) for key, value in payload.items()]


def load_davis_seed_map(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Davis UniProt candidate map not found: {path}\n"
            "Download davis_uniprot_candidates.tsv before running the audit."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        mapping = {
            row["h_id"].strip(): row["uniprot_id"].strip()
            for row in rows
            if row.get("h_id") and row.get("uniprot_id")
        }
    return mapping


def select_indices(
    total: int,
    indices: str,
    limit: int | None,
) -> list[int]:
    if indices:
        selected = []
        for value in indices.split(","):
            value = value.strip()
            if not value:
                continue
            index = int(value)
            if index < 0 or index >= total:
                raise ValueError(f"Index {index} is outside 0..{total - 1}")
            selected.append(index)
        return selected
    result = list(range(total))
    return result[:limit] if limit is not None else result


def alphafold_models(
    client: CachedHttpClient,
    accession: str,
) -> tuple[list[dict], str]:
    url = ALPHAFOLD_API.format(accession=quote(accession))
    payload, source = client.get_json(url, "alphafold")
    if not isinstance(payload, list):
        return [], source
    models = [
        item
        for item in payload
        if isinstance(item, dict)
        and not item.get("isComplex", False)
        and (item.get("sequence") or item.get("uniprotSequence"))
        and item.get("pdbUrl")
    ]
    return models, source


def uniprot_entry_accessions(
    client: CachedHttpClient,
    accession: str,
) -> list[str]:
    url = UNIPROT_ENTRY_API.format(accession=quote(accession))
    payload, _ = client.get_json(url, "uniprot_entry")
    if not isinstance(payload, dict):
        return []
    values = [
        str(payload.get("primaryAccession") or "").strip(),
        accession,
    ]
    return list(dict.fromkeys(value for value in values if value))


def uniprot_gene_accessions(
    client: CachedHttpClient,
    gene_hint: str,
    organism_id: int = 9606,
) -> list[str]:
    if not gene_hint:
        return []
    query_text = f"(gene:{gene_hint}) AND (organism_id:{organism_id})"
    url = UNIPROT_SEARCH_API.format(query=quote(query_text))
    payload, _ = client.get_json(url, "uniprot_search")
    if not isinstance(payload, dict):
        return []
    results = payload.get("results")
    if not isinstance(results, list):
        return []

    reviewed = []
    unreviewed = []
    for item in results:
        if not isinstance(item, dict):
            continue
        value = str(item.get("primaryAccession") or "").strip()
        if not value:
            continue
        if item.get("entryType") == "UniProtKB reviewed (Swiss-Prot)":
            reviewed.append(value)
        else:
            unreviewed.append(value)
    return list(dict.fromkeys(reviewed + unreviewed))


def candidate_accessions(
    client: CachedHttpClient,
    dataset: str,
    target_id: str,
    seed_accession: str,
) -> list[str]:
    candidates = [seed_accession]
    candidates.extend(uniprot_entry_accessions(client, seed_accession))
    if dataset == "davis" and "Pfalciparum" not in target_id and "Mtuberculosis" not in target_id:
        candidates.extend(
            uniprot_gene_accessions(client, target_gene_hint(target_id))
        )
    return list(dict.fromkeys(value for value in candidates if value))


def evaluate_models(
    client: CachedHttpClient,
    accessions: Iterable[str],
    target_sequence: str,
    aligner: PairwiseAligner,
) -> tuple[dict | None, AlignmentMetrics | None, str, list[str]]:
    best_model = None
    best_metrics = None
    best_accession = ""
    notes = []

    for accession in accessions:
        models, source = alphafold_models(client, accession)
        notes.append(f"{accession}:{len(models)}:{source}")
        for model in models:
            model_sequence = clean_sequence(
                str(model.get("sequence") or model.get("uniprotSequence") or "")
            )
            metrics = alignment_metrics(target_sequence, model_sequence, aligner)
            if best_metrics is None or metrics.rank > best_metrics.rank:
                best_model = model
                best_metrics = metrics
                best_accession = accession

            if (
                metrics.identity == 1.0
                and metrics.target_coverage == 1.0
                and metrics.model_coverage == 1.0
            ):
                return best_model, best_metrics, best_accession, notes

    return best_model, best_metrics, best_accession, notes


def classify(
    metrics: AlignmentMetrics | None,
    min_identity: float,
    min_target_coverage: float,
) -> str:
    if metrics is None:
        return "no_alphafold_model"
    if (
        metrics.identity == 1.0
        and metrics.target_coverage == 1.0
        and metrics.model_coverage == 1.0
    ):
        return "accepted_exact"
    if (
        metrics.identity >= min_identity
        and metrics.target_coverage >= min_target_coverage
    ):
        return "accepted_aligned"
    return "manual_review"


def audit(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root).resolve()
    structure_root = Path(args.structure_root).resolve()
    manifest_dir = structure_root / "manifests"
    cache_root = structure_root / "api_cache"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    targets = load_targets(data_root, args.dataset)
    selected_indices = select_indices(len(targets), args.indices, args.limit)
    seed_map = {}
    if args.dataset == "davis":
        seed_path = (
            Path(args.davis_map).resolve()
            if args.davis_map
            else manifest_dir / "davis_uniprot_candidates.tsv"
        )
        seed_map = load_davis_seed_map(seed_path)

    client = CachedHttpClient(
        cache_root=cache_root,
        retries=args.retries,
        timeout=args.timeout,
        sleep_seconds=args.sleep,
    )
    aligner = build_aligner()
    records = []

    print(
        f"Auditing {len(selected_indices)} of {len(targets)} "
        f"{args.dataset.upper()} targets..."
    )
    for position, target_index in enumerate(selected_indices, start=1):
        target_id, sequence = targets[target_index]
        seed_accession = (
            seed_map.get(target_id, "")
            if args.dataset == "davis"
            else target_id
        )
        record = AuditRecord(
            dataset=args.dataset,
            target_index=target_index,
            target_id=target_id,
            sequence_length=len(sequence),
            seed_accession=seed_accession,
        )

        if not seed_accession:
            record.status = "missing_seed_accession"
            record.notes = "No candidate UniProt accession"
            records.append(record)
            continue

        accessions = candidate_accessions(
            client,
            args.dataset,
            target_id,
            seed_accession,
        )
        model, metrics, selected_accession, notes = evaluate_models(
            client,
            accessions,
            sequence,
            aligner,
        )
        record.selected_accession = selected_accession
        record.notes = ";".join(notes)
        record.status = classify(
            metrics,
            args.min_identity,
            args.min_target_coverage,
        )

        if model is not None and metrics is not None:
            record.model_id = str(
                model.get("modelEntityId")
                or model.get("entryId")
                or ""
            )
            model_sequence = clean_sequence(
                str(model.get("sequence") or model.get("uniprotSequence") or "")
            )
            record.model_sequence_length = len(model_sequence)
            record.identity = metrics.identity
            record.target_coverage = metrics.target_coverage
            record.model_coverage = metrics.model_coverage
            record.pdb_url = str(model.get("pdbUrl") or "")

        records.append(record)
        print(
            f"[{position}/{len(selected_indices)}] "
            f"{target_index} {target_id}: {record.status} "
            f"id={record.identity:.4f} "
            f"target_cov={record.target_coverage:.4f} "
            f"model={record.model_id or '-'}"
        )

    suffix = "pilot" if args.indices or args.limit is not None else "full"
    output_path = (
        Path(args.output).resolve()
        if args.output
        else manifest_dir / f"{args.dataset}_alphafold_audit_{suffix}.tsv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=MANIFEST_FIELDS,
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(record.to_row() for record in records)

    counts = {}
    for record in records:
        counts[record.status] = counts.get(record.status, 0) + 1

    print("\nAudit complete")
    print("Manifest:", output_path)
    print("Status counts:", counts)
    return 0


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def download_file(
    url: str,
    destination: Path,
    retries: int,
    timeout: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        request = Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urlopen(request, timeout=timeout) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if temporary.stat().st_size < 1000:
                raise RuntimeError("Downloaded PDB is unexpectedly small")
            temporary.replace(destination)
            return
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def download(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    structure_root = Path(args.structure_root).resolve()
    raw_dir = structure_root / "raw"
    records = read_manifest(manifest_path)
    accepted_statuses = {"accepted_exact", "accepted_aligned"}
    selected = [
        row
        for row in records
        if row.get("status") in accepted_statuses
        and row.get("pdb_url")
        and row.get("model_id")
    ]
    if args.limit is not None:
        selected = selected[: args.limit]

    print(f"Downloading structures for {len(selected)} accepted targets...")
    completed = 0
    failures = []
    for index, row in enumerate(selected, start=1):
        model_id = row["model_id"]
        destination = raw_dir / f"{model_id}.pdb"
        if destination.exists() and destination.stat().st_size >= 1000:
            result = "existing"
        else:
            try:
                download_file(
                    row["pdb_url"],
                    destination,
                    retries=args.retries,
                    timeout=args.timeout,
                )
                result = "downloaded"
            except RuntimeError as error:
                failures.append(f"{row['target_id']}: {error}")
                print(f"[{index}/{len(selected)}] {row['target_id']}: FAILED")
                continue
        completed += 1
        print(
            f"[{index}/{len(selected)}] {row['target_id']}: "
            f"{result} -> {destination.name}"
        )

    print("\nDownload complete")
    print("Successful targets:", completed)
    print("Failed targets:", len(failures))
    for failure in failures[:20]:
        print(" -", failure)
    return 1 if failures else 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Davis/KIBA target-to-AlphaFold mappings and download "
            "only sequence-validated structures."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit",
        help="Validate candidate UniProt IDs against AlphaFold model sequences.",
    )
    audit_parser.add_argument(
        "--dataset",
        choices=("davis", "kiba"),
        required=True,
    )
    audit_parser.add_argument("--data-root", default="data")
    audit_parser.add_argument(
        "--structure-root",
        default="data/protein_structures",
    )
    audit_parser.add_argument(
        "--davis-map",
        default="",
        help="Optional path to davis_uniprot_candidates.tsv.",
    )
    audit_parser.add_argument(
        "--indices",
        default="",
        help="Comma-separated zero-based target indices for a pilot audit.",
    )
    audit_parser.add_argument("--limit", type=int, default=None)
    audit_parser.add_argument("--output", default="")
    audit_parser.add_argument("--min-identity", type=float, default=0.97)
    audit_parser.add_argument(
        "--min-target-coverage",
        type=float,
        default=0.90,
    )
    audit_parser.add_argument("--retries", type=int, default=3)
    audit_parser.add_argument("--timeout", type=int, default=30)
    audit_parser.add_argument("--sleep", type=float, default=0.15)
    audit_parser.set_defaults(handler=audit)

    download_parser = subparsers.add_parser(
        "download",
        help="Download sequence-validated structures from an audit manifest.",
    )
    download_parser.add_argument("--manifest", required=True)
    download_parser.add_argument(
        "--structure-root",
        default="data/protein_structures",
    )
    download_parser.add_argument("--limit", type=int, default=None)
    download_parser.add_argument("--retries", type=int, default=3)
    download_parser.add_argument("--timeout", type=int, default=60)
    download_parser.set_defaults(handler=download)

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
