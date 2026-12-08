#!/usr/bin/env python
from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple



import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


SCRIPT_PATH = Path(__file__).resolve()
SMAN_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SMAN_ROOT.parent
if str(SMAN_ROOT) not in sys.path:
    sys.path.insert(0, str(SMAN_ROOT))

PAIR_DEFAULTS = {3000: (346, 128), 5000: (374, 62)}


def str2bool(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def canonical_smiles(mol) -> Optional[str]:
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def write_pickle(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_pair(synergy_idx: int, sample_root: Path) -> Tuple[int, int]:
    pair = PAIR_DEFAULTS.get(int(synergy_idx))
    if pair is not None:
        return pair
    sample_paths = list(sample_root.glob("*/*/sample.pt"))
    if len(sample_paths) != 1:
        raise RuntimeError(
            f"unable to infer pair for synergy_idx={synergy_idx} under {sample_root}; "
            f"found {len(sample_paths)} sample.pt files"
        )
    pair_dir = sample_paths[0].parent
    return int(pair_dir.parent.name), int(pair_dir.name)


def build_eval_manifest(
    synergy_idx: int,
    vina_seed: int,
    eval_num_examples: int,
    sample_root: Path,
    result_root: Path,
    docking_mode: str,
) -> Tuple[dict, Path, Path, List[Path]]:
    pair = resolve_pair(synergy_idx, sample_root)
    sample_pt = sample_root / str(pair[0]) / str(pair[1]) / "sample.pt"
    if not sample_pt.exists():
        raise RuntimeError(f"sample.pt missing: {sample_pt}")
    sample_payload = torch.load(sample_pt, weights_only=False)
    mol_count = len(list(sample_payload.get("mols", [])))
    expected_examples = min(int(eval_num_examples), mol_count)
    pair_dir = result_root / str(pair[0]) / str(pair[1])
    eval_paths = [pair_dir / "eval_all_self.pkl", pair_dir / "eval_all.pkl"]
    manifest_path = pair_dir / "_eval_manifest.json"
    manifest = {
        "synergy_idx": int(synergy_idx),
        "pair": [int(pair[0]), int(pair[1])],
        "vina_seed": int(vina_seed),
        "eval_num_examples": int(eval_num_examples),
        "expected_eval_examples": int(expected_examples),
        "docking_mode": str(docking_mode),
        "sample_root": str(sample_root.resolve()),
        "result_root": str(result_root.resolve()),
        "sample_pt": str(sample_pt.resolve()),
        "sample_pt_sha256": sha256_file(sample_pt),
        "sample_pt_size": int(sample_pt.stat().st_size),
        "sample_pt_mtime_ns": int(sample_pt.stat().st_mtime_ns),
        "selection_stage": str(sample_payload.get("selection_stage", "")),
        "candidate_names": [str(name) for name in list(sample_payload.get("candidate_names", []))[:expected_examples]],
    }
    return manifest, manifest_path, pair_dir, eval_paths


def eval_cache_is_valid(manifest_path: Path, manifest: dict, eval_paths: Sequence[Path]) -> bool:
    if not manifest_path.exists():
        return False
    if any(not path.exists() for path in eval_paths):
        return False
    try:
        cached_manifest = json.loads(manifest_path.read_text())
    except Exception:
        return False
    if cached_manifest != manifest:
        return False
    expected_examples = int(manifest.get("expected_eval_examples", 0))
    for path in eval_paths:
        try:
            payload = load_pickle(path)
        except Exception:
            return False
        if len(payload) != expected_examples:
            return False
    return True


def invalidate_eval_cache(pair_dir: Path) -> None:
    if not pair_dir.exists():
        return
    for child in pair_dir.iterdir():
        if child.is_file() and (child.name.startswith("eval_all") or child.name == "_eval_manifest.json"):
            child.unlink()
        elif child.is_dir() and child.name.startswith("eval_"):
            shutil.rmtree(child)


def require_keys(payload: dict, path: Path, keys: Iterable[str]) -> None:
    missing = [key for key in keys if key not in payload]
    if missing:
        raise RuntimeError(f"{path} is missing required keys: {missing}")


def extract_mode_affinity(entry: dict, mode: str) -> Optional[float]:
    try:
        value = entry["vina"][mode][0]["affinity"]
    except Exception:
        return None
    return float(value) if finite_number(value) else None


def parse_eval_rows(self_entries: List[dict], target_entries: List[dict]) -> List[dict]:
    rows: List[dict] = []
    for idx, (self_entry, target_entry) in enumerate(zip(self_entries, target_entries)):
        chem = self_entry.get("chem_results") or target_entry.get("chem_results") or {}
        row = {
            "sample_idx": int(idx),
            "mol": self_entry.get("mol"),
            "smiles": self_entry.get("smiles") or target_entry.get("smiles"),
            "qed": chem.get("qed"),
            "sa": chem.get("sa"),
            "self_score": extract_mode_affinity(self_entry, "score_only"),
            "target2_score": extract_mode_affinity(target_entry, "score_only"),
            "self_min": extract_mode_affinity(self_entry, "minimize"),
            "target2_min": extract_mode_affinity(target_entry, "minimize"),
            "self_dock": extract_mode_affinity(self_entry, "dock"),
            "target2_dock": extract_mode_affinity(target_entry, "dock"),
        }
        if not all(
            finite_number(row[key])
            for key in (
                "qed",
                "sa",
                "self_score",
                "target2_score",
                "self_min",
                "target2_min",
                "self_dock",
                "target2_dock",
            )
        ):
            continue
        row["combined_score"] = float(row["self_score"] + row["target2_score"])
        row["combined_min"] = float(row["self_min"] + row["target2_min"])
        row["combined_dock"] = float(row["self_dock"] + row["target2_dock"])
        rows.append(row)
    return rows


def parse_score_eval_rows(self_entries: List[dict], target_entries: List[dict]) -> List[dict]:
    rows: List[dict] = []
    for idx, (self_entry, target_entry) in enumerate(zip(self_entries, target_entries)):
        chem = self_entry.get("chem_results") or target_entry.get("chem_results") or {}
        row = {
            "sample_idx": int(idx),
            "mol": self_entry.get("mol"),
            "smiles": self_entry.get("smiles") or target_entry.get("smiles"),
            "qed": chem.get("qed"),
            "sa": chem.get("sa"),
            "self_score": extract_mode_affinity(self_entry, "score_only"),
            "target2_score": extract_mode_affinity(target_entry, "score_only"),
            "self_min": extract_mode_affinity(self_entry, "minimize"),
            "target2_min": extract_mode_affinity(target_entry, "minimize"),
        }
        if not all(
            finite_number(row[key])
            for key in ("qed", "sa", "self_score", "target2_score", "self_min", "target2_min")
        ):
            continue
        row["combined_score"] = float(row["self_score"] + row["target2_score"])
        row["combined_min"] = float(row["self_min"] + row["target2_min"])
        rows.append(row)
    return rows


def summarize_metric_rows(rows: Sequence[dict]) -> Dict[str, float]:
    if not rows:
        raise RuntimeError("cannot summarize empty rows")
    return {
        "n": len(rows),
        "qed": float(sum(float(row["qed"]) for row in rows) / len(rows)),
        "sa": float(sum(float(row["sa"]) for row in rows) / len(rows)),
        "combined_score": float(sum(float(row["combined_score"]) for row in rows) / len(rows)),
        "combined_min": float(sum(float(row["combined_min"]) for row in rows) / len(rows)),
        "combined_dock": float(sum(float(row["combined_dock"]) for row in rows) / len(rows)),
    }


def maybe_summarize_eval(self_eval: Path, target_eval: Path) -> Optional[Dict[str, float]]:
    if not self_eval.exists() or not target_eval.exists():
        return None
    rows = parse_eval_rows(load_pickle(self_eval), load_pickle(target_eval))
    if not rows:
        return None
    return summarize_metric_rows(rows)


def morgan_fp(mol):
    if mol is None:
        return None
    try:
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    except Exception:
        return None


def max_pairwise_tanimoto(rows: Sequence[dict]) -> float:
    fps = [morgan_fp(row["mol"]) for row in rows]
    if any(fp is None for fp in fps):
        return 1.0
    values = [float(DataStructs.TanimotoSimilarity(a, b)) for a, b in itertools.combinations(fps, 2)]
    return max(values) if values else 1.0


def candidate_summary(record: dict) -> dict:
    combined_bottleneck = record.get("combined_bottleneck")
    combined_dock = record.get("combined_dock")
    summary = {
        "union_index": int(record.get("union_index", -1)),
        "name": str(record["name"]),
        "source_lane": str(record["source_lane"]),
        "origin": str(record["origin"]),
        "smiles": str(record["smiles"]),
        "canonical_smiles": str(record["canonical_smiles"]),
        "qed": float(record["qed"]),
        "sa": float(record["sa"]),
        "combined_score": float(record["combined_score"]),
        "combined_min": float(record["combined_min"]),
        "combined_dock": float(combined_dock) if combined_dock is not None else None,
        "combined_bottleneck": (
            float(combined_bottleneck) if combined_bottleneck is not None else None
        ),
    }
    for key in ("edit_operation", "edit_site_hint", "edit_intent", "boost_seed_name"):
        if key in record and record.get(key) not in (None, ""):
            summary[key] = str(record.get(key))
    return summary


def render_metric_table(rows: Dict[str, Optional[Dict[str, float]]]) -> List[str]:
    header = "| set | n | QED | SA | combined score | combined min | combined dock |"
    divider = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    body: List[str] = []
    for label, metrics in rows.items():
        if metrics is None:
            body.append(f"| {label} | 0 | NA | NA | NA | NA | NA |")
            continue
        body.append(
            "| {label} | {n} | {qed:.4f} | {sa:.4f} | {combined_score:.4f} | {combined_min:.4f} | {combined_dock:.4f} |".format(
                label=label,
                **metrics,
            )
        )
    return [header, divider] + body


def normalize_incumbent(record: dict) -> Optional[dict]:
    mol = record.get("mol")
    summary = dict(record.get("summary", {}))
    canonical = canonical_smiles(mol)
    if mol is None or not canonical:
        return None
    raw_values = (
        record.get("raw_score_target_a"),
        record.get("raw_score_target_b"),
        record.get("raw_min_target_a"),
        record.get("raw_min_target_b"),
        record.get("raw_full_target_a"),
        record.get("raw_full_target_b"),
        record.get("raw_full_combined"),
        record.get("raw_full_bottleneck"),
        summary.get("qed"),
        summary.get("sa"),
    )
    if not all(finite_number(value) for value in raw_values):
        return None
    return {
        "name": str(record.get("name", canonical)),
        "source_lane": str(record.get("source", record.get("source_lane", "archive"))),
        "origin": "incumbent",
        "mol": mol,
        "smiles": str(summary.get("smiles") or canonical),
        "canonical_smiles": canonical,
        "qed": float(summary["qed"]),
        "sa": float(summary["sa"]),
        "combined_score": float(record["raw_score_target_a"] + record["raw_score_target_b"]),
        "combined_min": float(record["raw_min_target_a"] + record["raw_min_target_b"]),
        "combined_dock": float(record["raw_full_combined"]),
        "combined_bottleneck": float(record["raw_full_bottleneck"]),
    }


def build_baseline_incumbents(baseline_sample: dict, baseline_rows: Sequence[dict]) -> List[dict]:
    candidates: List[dict] = []
    parent_records = list(baseline_sample.get("v10_1_parent_records") or [])
    if parent_records:
        candidates.extend(
            normalized
            for normalized in (
                normalize_incumbent(record)
                for record in sorted(
                    [item for item in parent_records if bool(item.get("is_archive_incumbent", False))],
                    key=lambda item: int(item.get("archive_local_index", 10**9)),
                )
            )
            if normalized is not None
        )
    if len(candidates) >= 3:
        return candidates[:3]

    mols = list(baseline_sample.get("mols") or [])
    smiles = list(baseline_sample.get("smiles") or [])
    for idx, row in enumerate(list(baseline_rows)[: len(mols)]):
        mol = mols[idx] if idx < len(mols) else row.get("mol")
        canonical = canonical_smiles(mol)
        if mol is None or not canonical:
            continue
        candidates.append(
            {
                "name": f"baseline_{idx+1}",
                "source_lane": "baseline_archive",
                "origin": "incumbent",
                "mol": mol,
                "smiles": str(smiles[idx] if idx < len(smiles) else row.get("smiles") or canonical),
                "canonical_smiles": canonical,
                "qed": float(row["qed"]),
                "sa": float(row["sa"]),
                "combined_score": float(row["combined_score"]),
                "combined_min": float(row["combined_min"]),
                "combined_dock": float(row["combined_dock"]),
                "combined_bottleneck": float(max(row["self_dock"], row["target2_dock"])),
            }
        )
    deduped: List[dict] = []
    seen: set[str] = set()
    for record in candidates:
        canonical = str(record["canonical_smiles"])
        if canonical in seen:
            continue
        seen.add(canonical)
        deduped.append(record)
        if len(deduped) >= 3:
            break
    return deduped


def normalize_challenger(record: dict) -> Optional[dict]:
    mol = record.get("mol")
    if mol is None or not bool(record.get("chem_gate_pass", False)):
        return None
    meta = dict(record.get("meta", {}))
    summary = dict(record.get("summary", {}))
    raw_values = (
        record.get("raw_score_target_a"),
        record.get("raw_score_target_b"),
        record.get("raw_min_target_a"),
        record.get("raw_min_target_b"),
        record.get("raw_full_target_a"),
        record.get("raw_full_target_b"),
        record.get("raw_full_combined"),
        record.get("raw_full_bottleneck"),
        summary.get("qed"),
        summary.get("sa"),
    )
    if not all(finite_number(value) for value in raw_values):
        return None
    if "dock_valid" in meta and not bool(meta.get("dock_valid")):
        return None
    canonical = canonical_smiles(mol)
    if not canonical:
        return None
    return {
        "name": str(record.get("name", canonical)),
        "source_lane": str(record.get("source_lane", "challenger")),
        "origin": "challenger",
        "mol": mol,
        "smiles": str(summary.get("smiles") or record.get("edited_smiles") or canonical),
        "canonical_smiles": canonical,
        "qed": float(summary["qed"]),
        "sa": float(summary["sa"]),
        "combined_score": float(record["raw_score_target_a"] + record["raw_score_target_b"]),
        "combined_min": float(record["raw_min_target_a"] + record["raw_min_target_b"]),
        "combined_dock": float(record["raw_full_combined"]),
        "combined_bottleneck": float(record["raw_full_bottleneck"]),
    }


def normalize_frontier_challenger(record: dict) -> Optional[dict]:
    mol = record.get("mol")
    if mol is None:
        return None
    summary = dict(record.get("summary", {}))
    raw_values = (
        record.get("raw_score_target_a"),
        record.get("raw_score_target_b"),
        record.get("raw_min_target_a"),
        record.get("raw_min_target_b"),
        summary.get("qed"),
        summary.get("sa"),
    )
    if not all(finite_number(value) for value in raw_values):
        return None
    canonical = canonical_smiles(mol)
    if not canonical:
        return None
    return {
        "name": str(record.get("name", canonical)),
        "source_lane": str(record.get("source_lane", "challenger")),
        "origin": "challenger",
        "mol": mol,
        "smiles": str(summary.get("smiles") or record.get("edited_smiles") or canonical),
        "canonical_smiles": canonical,
        "qed": float(summary["qed"]),
        "sa": float(summary["sa"]),
        "combined_score": float(record["raw_score_target_a"] + record["raw_score_target_b"]),
        "combined_min": float(record["raw_min_target_a"] + record["raw_min_target_b"]),
        "combined_dock": None,
        "combined_bottleneck": None,
        "novelty_to_incumbents": float(record.get("novelty_to_incumbents", 0.0)),
    }


def dedupe_challengers(records: Sequence[dict], incumbent_smiles: set[str]) -> List[dict]:
    best_by_smiles: Dict[str, dict] = {}
    for record in records:
        canonical = str(record["canonical_smiles"])
        if canonical in incumbent_smiles:
            continue
        current = best_by_smiles.get(canonical)
        if current is None or dedupe_sort_key(record) < dedupe_sort_key(current):
            best_by_smiles[canonical] = record
    deduped = list(best_by_smiles.values())
    deduped.sort(key=dedupe_sort_key)
    return deduped


def dedupe_sort_key(record: dict) -> Tuple[float, float, float, float, float, float, str]:
    return (
        float(record["combined_dock"]),
        float(record["combined_bottleneck"]),
        -float(record["qed"]),
        -float(record["sa"]),
        float(record["combined_min"]),
        float(record["combined_score"]),
        str(record["name"]),
    )


def dock_lane_sort_key(record: dict) -> Tuple[float, float, float, float, float, str]:
    return (
        float(record["combined_dock"]),
        float(record["combined_bottleneck"]),
        -float(record["qed"]),
        -float(record["sa"]),
        float(record["combined_score"]),
        str(record["name"]),
    )


def sa_lane_sort_key(record: dict) -> Tuple[float, float, float, float, str]:
    return (
        -float(record["sa"]),
        -float(record["qed"]),
        float(record["combined_dock"]),
        float(record["combined_score"]),
        str(record["name"]),
    )


def balanced_lane_sort_key(record: dict) -> Tuple[float, float, float, float, float, str]:
    return (
        float(record["combined_dock"]),
        -float(record["qed"]),
        -float(record["sa"]),
        float(record["combined_score"]),
        float(record["combined_min"]),
        str(record["name"]),
    )


def write_sample_pt(root: Path, pair: Tuple[int, int], payload: dict) -> Path:
    pair_dir = root / str(pair[0]) / str(pair[1])
    pair_dir.mkdir(parents=True, exist_ok=True)
    sample_pt = pair_dir / "sample.pt"
    torch.save(payload, sample_pt)
    return sample_pt


def build_union_lanes(
    challengers: Sequence[dict],
    baseline_metrics: Dict[str, float],
) -> Tuple[List[dict], Dict[str, dict]]:
    dock_lane = sorted(challengers, key=dock_lane_sort_key)[:6]
    sa_lane = sorted(
        [
            record
            for record in challengers
            if float(record["sa"]) >= float(baseline_metrics["sa"]) - 0.005
            and float(record["qed"]) >= float(baseline_metrics["qed"])
            and float(record["combined_dock"]) <= float(baseline_metrics["combined_dock"]) + 0.80
            and float(record["combined_score"]) <= float(baseline_metrics["combined_score"]) + 2.0
        ],
        key=sa_lane_sort_key,
    )[:3]
    balanced_lane = sorted(
        [
            record
            for record in challengers
            if float(record["sa"]) >= float(baseline_metrics["sa"]) - 0.01
            and float(record["qed"]) >= float(baseline_metrics["qed"])
            and float(record["combined_dock"]) <= float(baseline_metrics["combined_dock"]) + 0.50
        ],
        key=balanced_lane_sort_key,
    )[:3]

    lane_candidates = {
        "dock_lane": list(dock_lane),
        "sa_rescue_lane": list(sa_lane),
        "balanced_lane": list(balanced_lane),
    }
    lane_membership_summary: Dict[str, dict] = {
        lane: {
            "count": len(records),
            "candidate_names": [record["name"] for record in records],
        }
        for lane, records in lane_candidates.items()
    }

    frontier: List[dict] = []
    selected_smiles: set[str] = set()
    pointers = {lane: 0 for lane in lane_candidates}
    lane_order = ["dock_lane", "sa_rescue_lane", "balanced_lane"]
    while len(frontier) < 12:
        progressed = False
        for lane in lane_order:
            records = lane_candidates[lane]
            idx = pointers[lane]
            while idx < len(records):
                candidate = records[idx]
                idx += 1
                pointers[lane] = idx
                canonical = str(candidate["canonical_smiles"])
                if canonical in selected_smiles:
                    continue
                selected_smiles.add(canonical)
                selected = dict(candidate)
                selected["lane_tag"] = lane
                frontier.append(selected)
                progressed = True
                break
            if len(frontier) >= 12:
                break
        if not progressed:
            break

    for candidate in sorted(challengers, key=dock_lane_sort_key):
        if len(frontier) >= 12:
            break
        canonical = str(candidate["canonical_smiles"])
        if canonical in selected_smiles:
            continue
        selected_smiles.add(canonical)
        selected = dict(candidate)
        selected["lane_tag"] = "dock_backfill"
        frontier.append(selected)

    lane_membership_summary["selected_frontier"] = {
        "count": len(frontier),
        "candidate_names": [record["name"] for record in frontier],
        "lane_tags": [record["lane_tag"] for record in frontier],
    }
    return frontier, lane_membership_summary


def run_eval_suite(
    synergy_idx: int,
    vina_seed: int,
    eval_num_examples: int,
    env: dict,
    sample_root: Path,
    result_root: Path,
    docking_mode: str,
) -> None:
    manifest, manifest_path, pair_dir, eval_paths = build_eval_manifest(
        synergy_idx=synergy_idx,
        vina_seed=vina_seed,
        eval_num_examples=eval_num_examples,
        sample_root=sample_root,
        result_root=result_root,
        docking_mode=docking_mode,
    )
    if eval_cache_is_valid(manifest_path, manifest, eval_paths):
        return
    invalidate_eval_cache(pair_dir)
    commands = [
        [
            sys.executable,
            "-u",
            "dual_scripts/evaluate/evaluate_compose-self.py",
            "--synergy_idx",
            str(synergy_idx),
            "--sample_path",
            str(sample_root),
            "--result_path",
            str(result_root),
            "--eval_num_examples",
            str(eval_num_examples),
            "--docking_mode",
            docking_mode,
            "--vina_seed",
            str(vina_seed),
        ],
        [
            sys.executable,
            "-u",
            "dual_scripts/evaluate/evaluate_compose.py",
            "--synergy_idx",
            str(synergy_idx),
            "--sample_path",
            str(sample_root),
            "--result_path",
            str(result_root),
            "--eval_num_examples",
            str(eval_num_examples),
            "--docking_mode",
            docking_mode,
            "--vina_seed",
            str(vina_seed),
        ],
    ]
    for command in commands:
        subprocess.run(command, cwd=SMAN_ROOT, env=env, check=True)
    if not all(path.exists() for path in eval_paths):
        raise RuntimeError(f"evaluation outputs missing after run: {eval_paths}")
    write_json(manifest_path, manifest)


def official_record_from_row(candidate: dict, row: dict) -> dict:
    return {
        "union_index": int(candidate["union_index"]),
        "name": str(candidate["name"]),
        "source_lane": str(candidate["source_lane"]),
        "origin": str(candidate["origin"]),
        "lane_tag": str(candidate.get("lane_tag", "incumbent")),
        "mol": candidate["mol"],
        "smiles": str(candidate["smiles"]),
        "canonical_smiles": str(candidate["canonical_smiles"]),
        "qed": float(row["qed"]),
        "sa": float(row["sa"]),
        "combined_score": float(row["combined_score"]),
        "combined_min": float(row["combined_min"]),
        "combined_dock": float(row["combined_dock"]),
    }


def official_score_record_from_row(candidate: dict, row: dict) -> dict:
    return {
        "union_index": int(candidate["union_index"]),
        "name": str(candidate["name"]),
        "source_lane": str(candidate["source_lane"]),
        "origin": str(candidate["origin"]),
        "mol": candidate["mol"],
        "smiles": str(candidate["smiles"]),
        "canonical_smiles": str(candidate["canonical_smiles"]),
        "novelty_to_incumbents": float(candidate.get("novelty_to_incumbents", 0.0)),
        "qed": float(row["qed"]),
        "sa": float(row["sa"]),
        "combined_score": float(row["combined_score"]),
        "combined_min": float(row["combined_min"]),
    }


def lane_family(record: dict) -> str:
    lane = str(record.get("source_lane", ""))
    if lane in {"dock_edit_lane", "restart_resample_lane"}:
        return "dock"
    if lane in {"chem_rescue_lane", "balanced_edit_lane"}:
        return "chem"
    if str(record.get("origin")) == "incumbent":
        return "incumbent"
    return "other"


def shortlist_rank_key(record: dict) -> Tuple[int, float, float, float, float, float, str]:
    sa_floor = float(record.get("baseline_sa_floor", math.inf))
    sa_good = float(record["sa"]) >= sa_floor
    return (
        0 if sa_good else 1,
        float(record["combined_min"]),
        float(record["combined_score"]),
        -float(record["qed"]),
        -float(record["sa"]),
        -float(record.get("novelty_to_incumbents", 0.0)),
        str(record["name"]),
    )


def choose_score_shortlist(
    score_candidates: Sequence[dict],
    baseline_metrics: Dict[str, float],
    limit: int = 12,
) -> List[dict]:
    eligible = []
    sa_floor = float(baseline_metrics["sa"]) - 0.005
    for record in score_candidates:
        if float(record["qed"]) < float(baseline_metrics["qed"]) - 0.03:
            continue
        if float(record["sa"]) < float(baseline_metrics["sa"]) - 0.03:
            continue
        item = dict(record)
        item["baseline_sa_floor"] = sa_floor
        eligible.append(item)
    dock_pool = sorted(
        [item for item in eligible if lane_family(item) in {"dock", "incumbent"}],
        key=shortlist_rank_key,
    )
    chem_pool = sorted(
        [item for item in eligible if lane_family(item) == "chem"],
        key=shortlist_rank_key,
    )
    global_pool = sorted(eligible, key=shortlist_rank_key)
    selected: List[dict] = []
    selected_ids: set[int] = set()

    def take(records: Sequence[dict], quota: int) -> None:
        for item in records:
            if len(selected) >= limit or quota <= 0:
                break
            union_index = int(item["union_index"])
            if union_index in selected_ids:
                continue
            selected.append(dict(item))
            selected_ids.add(union_index)
            quota -= 1

    take(dock_pool, 4)
    take(chem_pool, 4)
    take(global_pool, 4)
    if len(selected) < limit:
        take(global_pool, limit - len(selected))

    sa_good_count = sum(1 for item in selected if float(item["sa"]) >= sa_floor)
    if sa_good_count < max(1, math.ceil(len(selected) / 2.0)):
        candidates = [
            item for item in global_pool
            if int(item["union_index"]) not in selected_ids and float(item["sa"]) >= sa_floor
        ]
        replaceable_indices = [
            idx for idx, item in enumerate(selected)
            if float(item["sa"]) < sa_floor
        ]
        for idx, candidate in zip(replaceable_indices, candidates):
            selected_ids.discard(int(selected[idx]["union_index"]))
            selected[idx] = dict(candidate)
            selected_ids.add(int(candidate["union_index"]))
    return selected[:limit]


def trio_rank_key_v10_1d(records: Sequence[dict]) -> Tuple[float, float, float, float, float, float, Tuple[str, ...]]:
    metrics = summarize_metric_rows(records)
    return (
        float(metrics["combined_dock"]),
        float(metrics["combined_min"]),
        -float(metrics["sa"]),
        -float(metrics["qed"]),
        float(metrics["combined_score"]),
        float(max_pairwise_tanimoto(records)),
        tuple(sorted(str(record["name"]) for record in records)),
    )


def trio_passes_v10_1d(records: Sequence[dict], baseline_metrics: Dict[str, float], tier: str) -> bool:
    metrics = summarize_metric_rows(records)
    if sum(1 for record in records if str(record["origin"]) == "challenger") < 1:
        return False
    if tier == "A":
        return (
            float(metrics["qed"]) >= float(baseline_metrics["qed"]) + 0.002
            and float(metrics["sa"]) >= float(baseline_metrics["sa"]) - 0.002
            and sum(1 for record in records if float(record["sa"]) < 0.545) <= 1
            and float(metrics["combined_score"]) <= float(baseline_metrics["combined_score"])
            and float(metrics["combined_min"]) <= float(baseline_metrics["combined_min"]) + 0.20
            and float(metrics["combined_dock"]) <= float(baseline_metrics["combined_dock"])
            and float(max_pairwise_tanimoto(records)) <= 0.80
        )
    if tier == "B":
        return (
            float(metrics["sa"]) >= float(baseline_metrics["sa"]) - 0.005
            and float(metrics["qed"]) >= float(baseline_metrics["qed"])
            and float(metrics["combined_score"]) <= float(baseline_metrics["combined_score"]) + 0.50
            and float(metrics["combined_min"]) <= float(baseline_metrics["combined_min"]) + 0.50
            and float(metrics["combined_dock"]) <= float(baseline_metrics["combined_dock"]) + 0.05
            and float(max_pairwise_tanimoto(records)) <= 0.85
        )
    if tier == "fallback":
        return sum(1 for record in records if str(record["origin"]) == "challenger") >= 1
    raise RuntimeError(f"unknown tier: {tier}")


def choose_best_trio(full_candidates: Sequence[dict], baseline_metrics: Dict[str, float]) -> Tuple[List[dict], str]:
    for tier in ("A", "B", "fallback"):
        combos = [
            combo
            for combo in itertools.combinations(full_candidates, 3)
            if trio_passes_v10_1d(combo, baseline_metrics, tier)
        ]
        if combos:
            return list(min(combos, key=trio_rank_key_v10_1d)), tier
    raise RuntimeError("failed to select a v10.1d trio")


def trio_rank_key(records: Sequence[dict]) -> Tuple[float, float, float, float, float, float, Tuple[str, ...]]:
    metrics = summarize_metric_rows(records)
    return (
        float(metrics["combined_dock"]),
        -float(metrics["sa"]),
        -float(metrics["qed"]),
        float(metrics["combined_score"]),
        float(metrics["combined_min"]),
        float(max_pairwise_tanimoto(records)),
        tuple(sorted(str(record["name"]) for record in records)),
    )


def trio_passes_tier(records: Sequence[dict], baseline_metrics: Dict[str, float], tier: str) -> bool:
    if sum(1 for record in records if str(record["origin"]) == "challenger") < 1:
        return False
    if sum(1 for record in records if float(record["sa"]) < 0.545) > 1:
        return False
    metrics = summarize_metric_rows(records)
    if tier == "A":
        return (
            float(metrics["sa"]) >= float(baseline_metrics["sa"]) - 0.005
            and float(metrics["qed"]) >= float(baseline_metrics["qed"]) + 0.002
        )
    if tier == "B":
        return (
            float(metrics["sa"]) >= float(baseline_metrics["sa"]) - 0.01
            and float(metrics["qed"]) >= float(baseline_metrics["qed"])
        )
    if tier == "C":
        return True
    raise RuntimeError(f"unknown tier: {tier}")


def gate_status(metrics: Optional[Dict[str, float]], baseline: Dict[str, float]) -> Dict[str, dict]:
    if metrics is None:
        return {
            "mean_qed": {"status": "FAIL", "reason": "missing_final_eval"},
            "mean_combined_dock": {"status": "FAIL", "reason": "missing_final_eval"},
            "mean_sa": {"status": "FAIL", "reason": "missing_final_eval"},
            "mean_combined_score": {"status": "FAIL", "reason": "missing_final_eval"},
            "mean_combined_min": {"status": "FAIL", "reason": "missing_final_eval"},
        }
    checks = {
        "mean_qed": (
            float(metrics["qed"]),
            ">=",
            float(baseline["qed"]) + 0.002,
            float(metrics["qed"]) >= float(baseline["qed"]) + 0.002,
        ),
        "mean_combined_dock": (
            float(metrics["combined_dock"]),
            "<=",
            float(baseline["combined_dock"]) - 0.05,
            float(metrics["combined_dock"]) <= float(baseline["combined_dock"]) - 0.05,
        ),
        "mean_sa": (
            float(metrics["sa"]),
            ">=",
            float(baseline["sa"]) - 0.005,
            float(metrics["sa"]) >= float(baseline["sa"]) - 0.005,
        ),
        "mean_combined_score": (
            float(metrics["combined_score"]),
            "<=",
            float(baseline["combined_score"]) + 0.50,
            float(metrics["combined_score"]) <= float(baseline["combined_score"]) + 0.50,
        ),
        "mean_combined_min": (
            float(metrics["combined_min"]),
            "<=",
            float(baseline["combined_min"]) + 0.50,
            float(metrics["combined_min"]) <= float(baseline["combined_min"]) + 0.50,
        ),
    }
    out = {}
    for name, (actual, op, threshold, passed) in checks.items():
        out[name] = {
            "status": "PASS" if passed else "FAIL",
            "actual": actual,
            "op": op,
            "threshold": threshold,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synergy_idx", type=int, default=3000)
    parser.add_argument("--pair_idx1", type=int, default=346)
    parser.add_argument("--pair_idx2", type=int, default=128)
    parser.add_argument(
        "--frontier_sample_pt",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_idx3000_frontier" / "346" / "128" / "sample.pt",
    )
    parser.add_argument(
        "--baseline_sample_pt",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1_idx3000_hybrid_full" / "346" / "128" / "sample.pt",
    )
    parser.add_argument(
        "--baseline_full_self_eval",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1_idx3000_hybrid_full_vina_full" / "346" / "128" / "eval_all_self.pkl",
    )
    parser.add_argument(
        "--baseline_full_target_eval",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1_idx3000_hybrid_full_vina_full" / "346" / "128" / "eval_all.pkl",
    )
    parser.add_argument(
        "--union_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_idx3000_union",
    )
    parser.add_argument(
        "--shortlist_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_idx3000_shortlist_full",
    )
    parser.add_argument(
        "--rescue_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_idx3000_rescue_full",
    )
    parser.add_argument(
        "--final_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_idx3000_final",
    )
    parser.add_argument(
        "--union_score_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_idx3000_union_vina_score",
    )
    parser.add_argument(
        "--union_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_idx3000_union_vina_full",
    )
    parser.add_argument(
        "--shortlist_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_idx3000_shortlist_vina_full",
    )
    parser.add_argument(
        "--rescue_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_idx3000_rescue_vina_full",
    )
    parser.add_argument(
        "--final_score_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_idx3000_final_vina_score",
    )
    parser.add_argument(
        "--final_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_idx3000_final_vina_full",
    )
    parser.add_argument(
        "--report_json",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_idx3000_report.json",
    )
    parser.add_argument(
        "--report_md",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_idx3000_report.md",
    )
    parser.add_argument(
        "--strongest_pointer",
        type=Path,
        default=SMAN_ROOT / "analysis" / "current_strongest_idx3000_v10_1d.txt",
    )
    parser.add_argument("--run_eval", type=str2bool, default=True)
    parser.add_argument("--vina_seed", type=int, default=2021)
    args = parser.parse_args()

    pair = (int(args.pair_idx1), int(args.pair_idx2))
    expanded_sample = torch.load(args.frontier_sample_pt)
    require_keys(
        expanded_sample,
        args.frontier_sample_pt,
        ("v10_1d_parent_records", "v10_1d_frontier_records", "v10_1d_lane_summary"),
    )

    baseline_rows = parse_eval_rows(load_pickle(args.baseline_full_self_eval), load_pickle(args.baseline_full_target_eval))
    baseline_metrics = summarize_metric_rows(baseline_rows)

    incumbents = [
        normalized
        for normalized in (
            normalize_incumbent(record)
            for record in sorted(
                [item for item in expanded_sample["v10_1d_parent_records"] if bool(item.get("is_archive_incumbent", False))],
                key=lambda item: int(item.get("archive_local_index", 10**9)),
            )
        )
        if normalized is not None
    ][:3]
    if len(incumbents) < 3:
        baseline_sample = torch.load(args.baseline_sample_pt)
        incumbents = build_baseline_incumbents(baseline_sample, baseline_rows)
    if len(incumbents) < 3:
        raise RuntimeError(f"expected 3 incumbents, found {len(incumbents)} even after baseline fallback")

    frontier_challengers = [
        normalized
        for normalized in (normalize_frontier_challenger(record) for record in list(expanded_sample["v10_1d_frontier_records"]))
        if normalized is not None
    ]
    deduped_union = []
    seen_smiles: set[str] = set()
    for record in list(incumbents) + list(frontier_challengers):
        canonical = str(record["canonical_smiles"])
        if canonical in seen_smiles:
            continue
        seen_smiles.add(canonical)
        deduped_union.append(dict(record))
        if len(deduped_union) >= 19:
            break
    union_candidates = deduped_union
    if len(union_candidates) < 3:
        raise RuntimeError(f"need at least 3 union candidates, found {len(union_candidates)}")
    for idx, record in enumerate(union_candidates):
        record["union_index"] = int(idx)

    union_payload = {
        "mols": [record["mol"] for record in union_candidates],
        "smiles": [record["smiles"] for record in union_candidates],
        "candidate_names": [record["name"] for record in union_candidates],
        "candidate_origins": [record["origin"] for record in union_candidates],
        "candidate_records_summary": [candidate_summary(record) for record in union_candidates],
        "lane_membership_summary": dict(expanded_sample.get("v10_1d_lane_summary", {})),
        "frontier_challenger_count": len(frontier_challengers),
        "frontier_incumbent_count": len(incumbents),
        "selection_stage": "v10_1d_union",
    }
    union_sample_pt = write_sample_pt(args.union_sample_root, pair, union_payload)

    union_score_self = args.union_score_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    union_score_target = args.union_score_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    union_full_self = args.union_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    union_full_target = args.union_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    shortlist_full_self = args.shortlist_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    shortlist_full_target = args.shortlist_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    rescue_full_self = args.rescue_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    rescue_full_target = args.rescue_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    final_score_self = args.final_score_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    final_score_target = args.final_score_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    final_full_self = args.final_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    final_full_target = args.final_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"

    if args.run_eval:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{SMAN_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

        eval_count = len(union_candidates)
        run_eval_suite(args.synergy_idx, args.vina_seed, eval_count, env, args.union_sample_root, args.union_score_root, "vina_score")

    if args.run_eval:
        union_score_self_rows = load_pickle(union_score_self)
        union_score_target_rows = load_pickle(union_score_target)
        union_score_rows = parse_score_eval_rows(union_score_self_rows, union_score_target_rows)
        score_candidates = [
            official_score_record_from_row(union_candidates[int(row["sample_idx"])], row)
            for row in union_score_rows
            if int(row["sample_idx"]) < len(union_candidates)
        ]
        selection_mode = "official_shortlist_eval"
    else:
        score_candidates = []
        for record in union_candidates:
            proxy = dict(record)
            proxy["combined_dock"] = float(proxy.get("combined_dock") or 0.0)
            score_candidates.append(proxy)
        selection_mode = "proxy_only"

    shortlist_candidates = choose_score_shortlist(score_candidates, baseline_metrics, limit=12)
    shortlist_payload = {
        "mols": [record["mol"] for record in shortlist_candidates],
        "smiles": [record["smiles"] for record in shortlist_candidates],
        "candidate_names": [record["name"] for record in shortlist_candidates],
        "candidate_origins": [record["origin"] for record in shortlist_candidates],
        "selection_stage": "v10_1d_shortlist_full",
    }
    shortlist_sample_pt = write_sample_pt(args.shortlist_sample_root, pair, shortlist_payload)

    shortlist_full_self_rows = []
    shortlist_full_target_rows = []
    full_candidates: List[dict] = []
    full_self_by_union_index: Dict[int, dict] = {}
    full_target_by_union_index: Dict[int, dict] = {}
    rescue_triggered = False
    rescue_candidates: List[dict] = []

    if args.run_eval:
        run_eval_suite(args.synergy_idx, args.vina_seed, len(shortlist_candidates), env, args.shortlist_sample_root, args.shortlist_full_root, "vina_full")
        shortlist_full_self_rows = load_pickle(shortlist_full_self)
        shortlist_full_target_rows = load_pickle(shortlist_full_target)
        parsed_shortlist_full = parse_eval_rows(shortlist_full_self_rows, shortlist_full_target_rows)
        full_candidates = [
            official_record_from_row(shortlist_candidates[int(row["sample_idx"])], row)
            for row in parsed_shortlist_full
            if int(row["sample_idx"]) < len(shortlist_candidates)
        ]
        for idx, row in enumerate(shortlist_full_self_rows):
            if idx < len(shortlist_candidates):
                full_self_by_union_index[int(shortlist_candidates[idx]["union_index"])] = row
        for idx, row in enumerate(shortlist_full_target_rows):
            if idx < len(shortlist_candidates):
                full_target_by_union_index[int(shortlist_candidates[idx]["union_index"])] = row
    else:
        for record in shortlist_candidates:
            proxy = dict(record)
            proxy["combined_dock"] = float(proxy.get("combined_dock") or 0.0)
            full_candidates.append(proxy)

    def trio_promoted(records: Sequence[dict]) -> bool:
        metrics = summarize_metric_rows(records)
        return all(item["status"] == "PASS" for item in gate_status(metrics, baseline_metrics).values())

    if args.run_eval:
        promoted_combo_exists = any(trio_promoted(combo) for combo in itertools.combinations(full_candidates, 3)) if len(full_candidates) >= 3 else False
        if not promoted_combo_exists:
            sa_floor = float(baseline_metrics["sa"]) - 0.005
            remaining = []
            shortlisted_ids = {int(x["union_index"]) for x in shortlist_candidates}
            for item in score_candidates:
                if int(item["union_index"]) in shortlisted_ids:
                    continue
                annotated = dict(item)
                annotated["baseline_sa_floor"] = sa_floor
                remaining.append(annotated)
            chem_remaining = sorted([item for item in remaining if lane_family(item) == "chem"], key=shortlist_rank_key)
            dock_remaining = sorted([item for item in remaining if lane_family(item) == "dock"], key=shortlist_rank_key)
            selected_rescue_ids: set[int] = set()
            for item in chem_remaining[:3] + dock_remaining[:3]:
                union_index = int(item["union_index"])
                if union_index in selected_rescue_ids:
                    continue
                rescue_candidates.append(dict(item))
                selected_rescue_ids.add(union_index)
            if rescue_candidates:
                rescue_triggered = True
                rescue_payload = {
                    "mols": [record["mol"] for record in rescue_candidates],
                    "smiles": [record["smiles"] for record in rescue_candidates],
                    "candidate_names": [record["name"] for record in rescue_candidates],
                    "candidate_origins": [record["origin"] for record in rescue_candidates],
                    "selection_stage": "v10_1d_rescue_full",
                }
                write_sample_pt(args.rescue_sample_root, pair, rescue_payload)
                run_eval_suite(args.synergy_idx, args.vina_seed, len(rescue_candidates), env, args.rescue_sample_root, args.rescue_full_root, "vina_full")
                rescue_full_self_rows = load_pickle(rescue_full_self)
                rescue_full_target_rows = load_pickle(rescue_full_target)
                parsed_rescue_full = parse_eval_rows(rescue_full_self_rows, rescue_full_target_rows)
                full_candidates.extend(
                    official_record_from_row(rescue_candidates[int(row["sample_idx"])], row)
                    for row in parsed_rescue_full
                    if int(row["sample_idx"]) < len(rescue_candidates)
                )
                for idx, row in enumerate(rescue_full_self_rows):
                    if idx < len(rescue_candidates):
                        full_self_by_union_index[int(rescue_candidates[idx]["union_index"])] = row
                for idx, row in enumerate(rescue_full_target_rows):
                    if idx < len(rescue_candidates):
                        full_target_by_union_index[int(rescue_candidates[idx]["union_index"])] = row

        merged_union_indices = [int(record["union_index"]) for record in full_candidates]
        merged_self = [full_self_by_union_index[idx] for idx in merged_union_indices if idx in full_self_by_union_index]
        merged_target = [full_target_by_union_index[idx] for idx in merged_union_indices if idx in full_target_by_union_index]
        write_pickle(union_full_self, merged_self)
        write_pickle(union_full_target, merged_target)

    if len(full_candidates) < 3:
        raise RuntimeError(f"need at least 3 fully evaluated candidates, found {len(full_candidates)}")

    selected_candidates, selected_tier = choose_best_trio(full_candidates, baseline_metrics)
    selected_union_indices = [int(record["union_index"]) for record in selected_candidates]
    selected_official_metrics = summarize_metric_rows(selected_candidates)
    selected_official_metrics["max_pairwise_tanimoto"] = float(max_pairwise_tanimoto(selected_candidates))

    final_sample_payload = {
        "mols": [record["mol"] for record in selected_candidates],
        "smiles": [record["smiles"] for record in selected_candidates],
        "candidate_names": [record["name"] for record in selected_candidates],
        "candidate_origins": [record["origin"] for record in selected_candidates],
        "selection_summary": {
            "synergy_idx": int(args.synergy_idx),
            "pair": [pair[0], pair[1]],
            "selection_mode": selection_mode,
            "selected_tier": selected_tier,
            "selected_union_indices": selected_union_indices,
            "selected_candidate_names": [record["name"] for record in selected_candidates],
            "selected_candidate_origins": [record["origin"] for record in selected_candidates],
            "selected_official_metrics": selected_official_metrics,
        },
        "selection_stage": "v10_1d_final_trio",
    }
    final_sample_pt = write_sample_pt(args.final_sample_root, pair, final_sample_payload)

    if args.run_eval:
        selected_score_self = [union_score_self_rows[idx] for idx in selected_union_indices]
        selected_score_target = [union_score_target_rows[idx] for idx in selected_union_indices]
        selected_full_self = [full_self_by_union_index[idx] for idx in selected_union_indices if idx in full_self_by_union_index]
        selected_full_target = [full_target_by_union_index[idx] for idx in selected_union_indices if idx in full_target_by_union_index]
        write_pickle(final_score_self, selected_score_self)
        write_pickle(final_score_target, selected_score_target)
        write_pickle(final_full_self, selected_full_self)
        write_pickle(final_full_target, selected_full_target)
        final_official_metrics = maybe_summarize_eval(final_full_self, final_full_target)
    else:
        final_official_metrics = None

    gates = gate_status(final_official_metrics, baseline_metrics)
    promoted = bool(args.run_eval) and final_official_metrics is not None and all(
        item["status"] == "PASS" for item in gates.values()
    )
    strongest_path = final_sample_pt.resolve() if promoted else args.baseline_sample_pt.resolve()
    args.strongest_pointer.parent.mkdir(parents=True, exist_ok=True)
    args.strongest_pointer.write_text(str(strongest_path) + "\n")

    report = {
        "synergy_idx": int(args.synergy_idx),
        "pair": [pair[0], pair[1]],
        "frontier_sample_pt": str(args.frontier_sample_pt.resolve()),
        "baseline_sample_pt": str(args.baseline_sample_pt.resolve()),
        "union_sample_pt": str(union_sample_pt.resolve()),
        "shortlist_sample_pt": str(shortlist_sample_pt.resolve()),
        "final_sample_pt": str(final_sample_pt.resolve()),
        "selection_mode": selection_mode,
        "selected_tier": selected_tier,
        "selected_union_indices": selected_union_indices,
        "frontier_union_counts": {
            "frontier_challenger_count": len(frontier_challengers),
            "frontier_incumbent_count": len(incumbents),
            "union_pool_count": len(union_candidates),
            "score_shortlist_count": len(shortlist_candidates),
            "full_pool_count": len(full_candidates),
            "rescue_full_count": len(rescue_candidates),
        },
        "lane_membership_summary": dict(expanded_sample.get("v10_1d_lane_summary", {})),
        "baseline_metrics": baseline_metrics,
        "selected_candidate_names": [record["name"] for record in selected_candidates],
        "selected_candidate_origins": [record["origin"] for record in selected_candidates],
        "selected_candidate_summary": [candidate_summary(record) for record in selected_candidates],
        "selected_official_metrics": selected_official_metrics,
        "final_official_metrics": final_official_metrics,
        "gates": gates,
        "rescue_triggered": bool(rescue_triggered),
        "promotion_decision": "PROMOTED" if promoted else "NOT_PROMOTED",
        "current_strongest_sample_path": str(strongest_path),
        "run_eval": bool(args.run_eval),
    }
    write_json(args.report_json, report)

    lines: List[str] = []
    lines.append("# v10.1d Frontier + Official-Shortlist Report")
    lines.append("")
    lines.append(f"- decision: **{'PROMOTED' if promoted else 'NOT PROMOTED'}**")
    lines.append(f"- strongest sample path: `{strongest_path}`")
    lines.append(f"- frontier sample: `{args.frontier_sample_pt.resolve()}`")
    lines.append(f"- union sample: `{union_sample_pt.resolve()}`")
    lines.append(f"- shortlist sample: `{shortlist_sample_pt.resolve()}`")
    lines.append(f"- final sample: `{final_sample_pt.resolve()}`")
    lines.append(f"- selection mode: `{selection_mode}`")
    lines.append(f"- selected tier: `{selected_tier}`")
    lines.append(f"- rescue triggered: `{bool(rescue_triggered)}`")
    lines.append("")
    lines.append("## Frontier Counts")
    lines.append("")
    lines.append(f"- frontier challengers: `{len(frontier_challengers)}`")
    lines.append(f"- preserved incumbents: `{len(incumbents)}`")
    lines.append(f"- union pool: `{len(union_candidates)}`")
    lines.append(f"- score shortlist: `{len(shortlist_candidates)}`")
    lines.append(f"- full-evaluated pool: `{len(full_candidates)}`")
    lines.append(f"- rescue additions: `{len(rescue_candidates)}`")
    lines.append("")
    lines.append("## Lane Membership")
    lines.append("")
    for lane, info in dict(expanded_sample.get("v10_1d_lane_summary", {})).items():
        lines.append(f"- `{lane}`: count `{info.get('count')}` names `{info.get('candidate_names', [])}`")
    lines.append("")
    lines.append("## Selected Trio")
    lines.append("")
    for record in selected_candidates:
        lines.append(
            f"- `{record['name']}` [{record['origin']}] lane `{record.get('source_lane', 'incumbent')}` "
            f"QED `{record['qed']:.4f}` SA `{record['sa']:.4f}` score `{record['combined_score']:.4f}` "
            f"min `{record['combined_min']:.4f}` dock `{record['combined_dock']:.4f}`"
        )
    lines.append("")
    lines.extend(
        render_metric_table(
            {
                "baseline_v10.1": baseline_metrics,
                "selected_union_v10.1d": selected_official_metrics,
                "final_official_v10.1d": final_official_metrics,
            }
        )
    )
    lines.append("")
    lines.append("## Gate Status")
    lines.append("")
    for name, item in gates.items():
        if item["status"] == "PASS":
            lines.append(f"- `{name}`: PASS (`{item['actual']:.4f} {item['op']} {item['threshold']:.4f}`)")
        else:
            reason = item.get("reason")
            if reason is not None:
                lines.append(f"- `{name}`: FAIL (`{reason}`)")
            else:
                lines.append(f"- `{name}`: FAIL (`{item['actual']:.4f} {item['op']} {item['threshold']:.4f}`)")
    lines.append("")
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
