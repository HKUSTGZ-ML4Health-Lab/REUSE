#!/usr/bin/env python
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SMAN_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SMAN_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SMAN_ROOT) not in sys.path:
    sys.path.insert(0, str(SMAN_ROOT))

import run_v10_1d_finalize as base


HARD_QED_FLOOR = 0.50
HARD_SA_FLOOR = 0.50
GOOD_QED_FLOOR = 0.55
GOOD_SA_FLOOR = 0.55

PAIR_DEFAULTS = {
    3000: (346, 128),
    5000: (374, 62),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synergy_idx", type=int, default=3000)
    parser.add_argument("--pair_idx1", type=int, default=346)
    parser.add_argument("--pair_idx2", type=int, default=128)
    parser.add_argument(
        "--frontier_sample_pt",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_dock_idx3000_frontier" / "346" / "128" / "sample.pt",
    )
    parser.add_argument(
        "--union_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_dock_idx3000_union",
    )
    parser.add_argument(
        "--shortlist_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_dock_idx3000_shortlist_full",
    )
    parser.add_argument(
        "--rescue_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_dock_idx3000_rescue_full",
    )
    parser.add_argument(
        "--final_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_dock_idx3000_final",
    )
    parser.add_argument(
        "--union_score_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_dock_idx3000_union_vina_score",
    )
    parser.add_argument(
        "--shortlist_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_dock_idx3000_shortlist_vina_full",
    )
    parser.add_argument(
        "--rescue_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_dock_idx3000_rescue_vina_full",
    )
    parser.add_argument(
        "--final_score_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_dock_idx3000_final_vina_score",
    )
    parser.add_argument(
        "--final_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_dock_idx3000_final_vina_full",
    )
    parser.add_argument(
        "--report_json",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_fix4_dock_idx3000_report.json",
    )
    parser.add_argument(
        "--report_md",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_fix4_dock_idx3000_report.md",
    )
    parser.add_argument(
        "--pointer_path",
        type=Path,
        default=SMAN_ROOT / "analysis" / "current_fix4_dock_idx3000.txt",
    )
    parser.add_argument("--run_eval", type=base.str2bool, default=True)
    parser.add_argument("--vina_seed", type=int, default=2021)
    return parser


def score_only_parent_record(record: dict) -> Optional[dict]:
    mol = record.get("mol")
    summary = dict(record.get("summary", {}))
    canonical = base.canonical_smiles(mol)
    if mol is None or not canonical:
        return None
    values = (
        summary.get("qed"),
        summary.get("sa"),
        record.get("raw_score_target_a"),
        record.get("raw_score_target_b"),
        record.get("raw_min_target_a"),
        record.get("raw_min_target_b"),
    )
    if not all(base.finite_number(v) for v in values):
        return None
    fix4_role = str(record.get("fix4_parent_role", "extra"))
    parent_mode = str(record.get("fix4_parent_mode", "archive_seeded"))
    if fix4_role == "anchor" and bool(record.get("is_archive_incumbent", False)) and parent_mode == "archive_seeded":
        origin = "incumbent"
    elif fix4_role == "anchor":
        origin = "anchor"
    else:
        origin = "parent"
    dock_proxy = record.get("raw_full_combined")
    return {
        "name": str(record.get("name", canonical)),
        "source_lane": "anchor_parent",
        "origin": origin,
        "parent_role": fix4_role,
        "mol": mol,
        "smiles": str(summary.get("smiles") or canonical),
        "canonical_smiles": canonical,
        "qed": float(summary["qed"]),
        "sa": float(summary["sa"]),
        "combined_score": float(record["raw_score_target_a"] + record["raw_score_target_b"]),
        "combined_min": float(record["raw_min_target_a"] + record["raw_min_target_b"]),
        "combined_dock": float(dock_proxy) if base.finite_number(dock_proxy) else None,
        "combined_bottleneck": None,
        "novelty_to_incumbents": float(record.get("novelty_to_incumbents", 0.0)),
    }


def normalize_frontier_candidate(record: dict) -> Optional[dict]:
    mol = record.get("mol")
    summary = dict(record.get("summary", {}))
    canonical = base.canonical_smiles(mol)
    if mol is None or not canonical:
        return None
    values = (
        summary.get("qed"),
        summary.get("sa"),
        record.get("raw_score_target_a"),
        record.get("raw_score_target_b"),
        record.get("raw_min_target_a"),
        record.get("raw_min_target_b"),
    )
    if not all(base.finite_number(v) for v in values):
        return None
    dock_proxy = record.get("raw_full_combined")
    if not base.finite_number(dock_proxy) and base.finite_number(record.get("raw_full_target_a")) and base.finite_number(record.get("raw_full_target_b")):
        dock_proxy = float(record["raw_full_target_a"]) + float(record["raw_full_target_b"])
    return {
        "name": str(record.get("name", canonical)),
        "source_lane": str(record.get("source_lane", "challenger")),
        "origin": "challenger",
        "parent_role": "challenger",
        "mol": mol,
        "smiles": str(summary.get("smiles") or record.get("edited_smiles") or canonical),
        "canonical_smiles": canonical,
        "qed": float(summary["qed"]),
        "sa": float(summary["sa"]),
        "combined_score": float(record["raw_score_target_a"] + record["raw_score_target_b"]),
        "combined_min": float(record["raw_min_target_a"] + record["raw_min_target_b"]),
        "combined_dock": float(dock_proxy) if base.finite_number(dock_proxy) else None,
        "combined_bottleneck": (
            float(record["raw_full_bottleneck"]) if base.finite_number(record.get("raw_full_bottleneck")) else None
        ),
        "novelty_to_incumbents": float(record.get("novelty_to_incumbents", 0.0)),
    }


def normalize_union_candidate(record: dict) -> dict:
    item = dict(record)
    dock_proxy = item.get("combined_dock")
    if not base.finite_number(dock_proxy):
        dock_proxy = float(item["combined_min"])
    item["proxy_combined_dock"] = float(dock_proxy)
    return item


def build_union_candidates(sample: dict, cap: int = 16) -> List[dict]:
    anchors = [
        normalized
        for normalized in (
            score_only_parent_record(record)
            for record in list(sample.get("v10_1d_parent_records", []))
            if str(record.get("fix4_parent_role", "")) == "anchor" or bool(record.get("is_archive_incumbent", False))
        )
        if normalized is not None
    ]
    anchors = anchors[:3]
    challengers = [
        normalized
        for normalized in (normalize_frontier_candidate(record) for record in list(sample.get("v10_1d_frontier_records", [])))
        if normalized is not None
    ]
    deduped: List[dict] = []
    seen: set[str] = set()
    for record in list(anchors) + list(challengers):
        canonical = str(record["canonical_smiles"])
        if canonical in seen:
            continue
        seen.add(canonical)
        deduped.append(normalize_union_candidate(record))
        if len(deduped) >= cap:
            break
    for idx, record in enumerate(deduped):
        record["union_index"] = int(idx)
    return deduped


def official_score_candidate(candidate: dict, row: dict) -> dict:
    item = base.official_score_record_from_row(candidate, row)
    item["source_lane"] = str(candidate["source_lane"])
    item["origin"] = str(candidate["origin"])
    item["parent_role"] = str(candidate.get("parent_role", "challenger"))
    item["proxy_combined_dock"] = float(candidate["proxy_combined_dock"])
    return item


def proxy_score_candidate(candidate: dict) -> dict:
    return {
        "union_index": int(candidate["union_index"]),
        "name": str(candidate["name"]),
        "source_lane": str(candidate["source_lane"]),
        "origin": str(candidate["origin"]),
        "parent_role": str(candidate.get("parent_role", "challenger")),
        "mol": candidate["mol"],
        "smiles": str(candidate["smiles"]),
        "canonical_smiles": str(candidate["canonical_smiles"]),
        "novelty_to_incumbents": float(candidate.get("novelty_to_incumbents", 0.0)),
        "qed": float(candidate["qed"]),
        "sa": float(candidate["sa"]),
        "combined_score": float(candidate["combined_score"]),
        "combined_min": float(candidate["combined_min"]),
        "proxy_combined_dock": float(candidate["proxy_combined_dock"]),
    }


def full_proxy_candidate(candidate: dict) -> dict:
    item = dict(candidate)
    item["combined_dock"] = float(candidate["proxy_combined_dock"])
    return item


def chemistry_admissible(record: dict) -> bool:
    return float(record["qed"]) >= HARD_QED_FLOOR and float(record["sa"]) >= HARD_SA_FLOOR


def lane_rank_key(record: dict, lane: str) -> Tuple[float, float, float, float, float, str]:
    if lane == "dock_edit_lane":
        return (
            float(record["combined_score"]),
            float(record["combined_min"]),
            -float(record["qed"]),
            -float(record["sa"]),
            -float(record.get("novelty_to_incumbents", 0.0)),
            str(record["name"]),
        )
    if lane == "balanced_edit_lane":
        return (
            float(record["combined_min"]),
            float(record["combined_score"]),
            -float(record["sa"]),
            -float(record["qed"]),
            -float(record.get("novelty_to_incumbents", 0.0)),
            str(record["name"]),
        )
    return (
        float(record["combined_min"]),
        float(record["combined_score"]),
        -float(record["qed"]),
        -float(record["sa"]),
        -float(record.get("novelty_to_incumbents", 0.0)),
        str(record["name"]),
    )


def shortlist_global_key(record: dict) -> Tuple[float, float, float, float, float, str]:
    return (
        float(record["combined_min"]),
        float(record["combined_score"]),
        -float(record["qed"]),
        -float(record["sa"]),
        -float(record.get("novelty_to_incumbents", 0.0)),
        str(record["name"]),
    )


def shortlist_counts(records: Sequence[dict]) -> Dict[str, int]:
    return {
        "anchors_or_incumbents": sum(1 for item in records if str(item["origin"]) in {"anchor", "incumbent"}),
        "balanced": sum(1 for item in records if str(item["source_lane"]) == "balanced_edit_lane"),
        "dock": sum(1 for item in records if str(item["source_lane"]) == "dock_edit_lane"),
        "chem": sum(1 for item in records if str(item["source_lane"]) == "chem_rescue_lane"),
        "restart": sum(1 for item in records if str(item["source_lane"]) == "restart_resample_lane"),
        "sa_good": sum(1 for item in records if float(item["sa"]) >= GOOD_SA_FLOOR),
        "qed_good": sum(1 for item in records if float(item["qed"]) >= GOOD_QED_FLOOR),
    }


def choose_shortlist(score_candidates: Sequence[dict], limit: int = 12) -> List[dict]:
    eligible = [dict(item) for item in score_candidates if chemistry_admissible(item)]
    anchors = sorted(
        [item for item in eligible if str(item["origin"]) in {"anchor", "incumbent"}],
        key=shortlist_global_key,
    )
    balanced = sorted(
        [item for item in eligible if str(item["source_lane"]) == "balanced_edit_lane"],
        key=lambda item: lane_rank_key(item, "balanced_edit_lane"),
    )
    dock = sorted(
        [item for item in eligible if str(item["source_lane"]) == "dock_edit_lane"],
        key=lambda item: lane_rank_key(item, "dock_edit_lane"),
    )
    chem = sorted(
        [item for item in eligible if str(item["source_lane"]) == "chem_rescue_lane"],
        key=shortlist_global_key,
    )
    restart = sorted(
        [item for item in eligible if str(item["source_lane"]) == "restart_resample_lane"],
        key=shortlist_global_key,
    )
    global_pool = sorted(eligible, key=shortlist_global_key)

    selected: List[dict] = []
    selected_ids: set[int] = set()

    def add_from(pool: Sequence[dict], quota: int, predicate=None) -> None:
        for item in pool:
            if quota <= 0 or len(selected) >= limit:
                break
            if int(item["union_index"]) in selected_ids:
                continue
            if predicate is not None and not predicate(item):
                continue
            selected.append(dict(item))
            selected_ids.add(int(item["union_index"]))
            quota -= 1

    add_from(anchors, 2)
    add_from(balanced, 4)
    add_from(dock, 3)
    add_from(chem, 2, predicate=lambda item: float(item["sa"]) >= GOOD_SA_FLOOR)
    add_from([item for item in global_pool if str(item["source_lane"]) != "restart_resample_lane"], limit - len(selected))
    if len(selected) < limit:
        add_from(global_pool, limit - len(selected))

    def remaining(pool: Sequence[dict]) -> List[dict]:
        return [dict(item) for item in pool if int(item["union_index"]) not in selected_ids]

    def replace_worst(predicate_bad, replacements: Sequence[dict]) -> None:
        nonlocal selected, selected_ids
        bad_indices = [idx for idx, item in enumerate(selected) if predicate_bad(item)]
        bad_indices.sort(key=lambda idx: shortlist_global_key(selected[idx]), reverse=True)
        for replacement in replacements:
            if not bad_indices:
                break
            idx = bad_indices.pop(0)
            selected_ids.discard(int(selected[idx]["union_index"]))
            selected[idx] = dict(replacement)
            selected_ids.add(int(replacement["union_index"]))

    counts = shortlist_counts(selected)
    if counts["balanced"] < 4:
        replace_worst(
            lambda item: str(item["source_lane"]) != "balanced_edit_lane" and str(item["origin"]) not in {"anchor", "incumbent"},
            remaining(balanced),
        )
    counts = shortlist_counts(selected)
    if counts["dock"] < 3:
        replace_worst(
            lambda item: str(item["source_lane"]) not in {"dock_edit_lane", "balanced_edit_lane"},
            remaining(dock),
        )
    counts = shortlist_counts(selected)
    if counts["sa_good"] < 4:
        replace_worst(
            lambda item: float(item["sa"]) < GOOD_SA_FLOOR,
            [item for item in remaining(global_pool) if float(item["sa"]) >= GOOD_SA_FLOOR],
        )
    counts = shortlist_counts(selected)
    if counts["qed_good"] < 4:
        replace_worst(
            lambda item: float(item["qed"]) < GOOD_QED_FLOOR,
            [item for item in remaining(global_pool) if float(item["qed"]) >= GOOD_QED_FLOOR],
        )

    selected.sort(key=shortlist_global_key)
    return selected[:limit]


def trio_rank_key(metrics: Dict[str, float], rows: Sequence[dict]) -> Tuple[float, float, float, float, float, float, Tuple[str, ...]]:
    return (
        float(metrics["combined_dock"]),
        float(metrics["combined_min"]),
        -float(metrics["sa"]),
        -float(metrics["qed"]),
        float(metrics["combined_score"]),
        float(base.max_pairwise_tanimoto(rows)),
        tuple(sorted(str(item["name"]) for item in rows)),
    )


def trio_structure_ok(rows: Sequence[dict], mode: str) -> bool:
    if any(not chemistry_admissible(item) for item in rows):
        return False
    if float(base.max_pairwise_tanimoto(rows)) > 0.85:
        return False
    lane_counts = {
        "dock": sum(1 for item in rows if str(item["source_lane"]) == "dock_edit_lane"),
        "balanced": sum(1 for item in rows if str(item["source_lane"]) == "balanced_edit_lane"),
        "chem": sum(1 for item in rows if str(item["source_lane"]) == "chem_rescue_lane"),
        "anchor": sum(1 for item in rows if str(item["origin"]) in {"anchor", "incumbent"}),
    }
    if lane_counts["chem"] > 1:
        return False
    if mode == "hard":
        return lane_counts["dock"] >= 1 and lane_counts["balanced"] >= 1
    if mode == "relax_balanced_anchor":
        return lane_counts["balanced"] >= 2 and lane_counts["anchor"] >= 1
    if mode == "relax_dock_balanced":
        return lane_counts["dock"] >= 2 and lane_counts["balanced"] >= 1
    return False


def choose_best_trio(full_candidates: Sequence[dict]) -> Tuple[List[dict], str]:
    candidates = [dict(item) for item in full_candidates if chemistry_admissible(item)]
    if len(candidates) < 3:
        raise RuntimeError(f"need at least 3 admissible candidates, found {len(candidates)}")
    for mode, label in (
        ("hard", "hard"),
        ("relax_balanced_anchor", "relax_2balanced_1anchor"),
        ("relax_dock_balanced", "relax_2dock_1balanced"),
    ):
        analyses = []
        for combo in itertools.combinations(candidates, 3):
            if trio_structure_ok(combo, mode):
                metrics = base.summarize_metric_rows(combo)
                analyses.append((trio_rank_key(metrics, combo), combo))
        if analyses:
            return list(min(analyses, key=lambda item: item[0])[1]), label
    fallback = []
    for combo in itertools.combinations(candidates, 3):
        if float(base.max_pairwise_tanimoto(combo)) <= 0.85:
            metrics = base.summarize_metric_rows(combo)
            fallback.append((trio_rank_key(metrics, combo), combo))
    if not fallback:
        raise RuntimeError("no admissible trio after chemistry floors and tanimoto cap")
    return list(min(fallback, key=lambda item: item[0])[1]), "fallback"


def shortlist_has_valid_trio(rows: Sequence[dict]) -> bool:
    try:
        choose_best_trio(rows)
        return True
    except RuntimeError:
        return False


def choose_rescue_candidates(score_candidates: Sequence[dict], shortlisted_ids: set[int], limit: int = 3) -> List[dict]:
    eligible = [
        dict(item)
        for item in score_candidates
        if int(item["union_index"]) not in shortlisted_ids and chemistry_admissible(item)
    ]
    balanced = sorted(
        [item for item in eligible if str(item["source_lane"]) == "balanced_edit_lane" and float(item["sa"]) >= GOOD_SA_FLOOR],
        key=lambda item: lane_rank_key(item, "balanced_edit_lane"),
    )
    dock = sorted(
        [item for item in eligible if str(item["source_lane"]) == "dock_edit_lane"],
        key=lambda item: lane_rank_key(item, "dock_edit_lane"),
    )
    selected: List[dict] = []
    selected_ids: set[int] = set()

    def add_from(pool: Sequence[dict], quota: int) -> None:
        for item in pool:
            if quota <= 0 or len(selected) >= limit:
                break
            if int(item["union_index"]) in selected_ids:
                continue
            selected.append(dict(item))
            selected_ids.add(int(item["union_index"]))
            quota -= 1

    add_from(balanced, 2)
    add_from(dock, 1)
    return selected[:limit]


def load_dualdiff_reference(synergy_idx: int) -> dict:
    if int(synergy_idx) == 3000:
        sample_pt = REPO_ROOT / "official_idx0_repro" / "outputs" / "composition_score_sample" / "346" / "128" / "sample.pt"
        full_self = REPO_ROOT / "official_idx0_repro" / "outputs_eval" / "composition_score_sample_vina_full" / "346" / "128" / "eval_all_self.pkl"
        full_target = REPO_ROOT / "official_idx0_repro" / "outputs_eval" / "composition_score_sample_vina_full" / "346" / "128" / "eval_all.pkl"
    elif int(synergy_idx) == 5000:
        sample_pt = REPO_ROOT / "official_idx0_repro" / "outputs" / "sman_repro_shared_preprocess" / "374" / "62" / "sample.pt"
        full_self = REPO_ROOT / "official_idx0_repro" / "outputs_eval" / "sman_repro_shared_preprocess_vina_full" / "374" / "62" / "eval_all_self.pkl"
        full_target = REPO_ROOT / "official_idx0_repro" / "outputs_eval" / "sman_repro_shared_preprocess_vina_full" / "374" / "62" / "eval_all.pkl"
    else:
        raise RuntimeError(f"no DualDiff reference configured for synergy_idx={synergy_idx}")
    sample = torch.load(sample_pt, weights_only=False)
    rows = base.parse_eval_rows(base.load_pickle(full_self), base.load_pickle(full_target))
    mean_metrics = base.summarize_metric_rows(rows)
    mols = list(sample.get("mols", []))
    smiles = list(sample.get("smiles", []))
    candidates = []
    for row in rows:
        idx = int(row["sample_idx"])
        if idx >= len(mols):
            continue
        candidates.append({
            "union_index": idx,
            "name": f"dualdiff_{idx:03d}",
            "source_lane": "dualdiff",
            "origin": "dualdiff",
            "mol": mols[idx],
            "smiles": smiles[idx] if idx < len(smiles) else row.get("smiles"),
            "canonical_smiles": base.canonical_smiles(mols[idx]),
            "qed": float(row["qed"]),
            "sa": float(row["sa"]),
            "combined_score": float(row["combined_score"]),
            "combined_min": float(row["combined_min"]),
            "combined_dock": float(row["combined_dock"]),
        })
    top3_eligible = [item for item in candidates if chemistry_admissible(item)]
    top3 = None
    top3_metrics = None
    if len(top3_eligible) >= 3:
        ranked = []
        for combo in itertools.combinations(top3_eligible, 3):
            if float(base.max_pairwise_tanimoto(combo)) > 0.85:
                continue
            metrics = base.summarize_metric_rows(combo)
            ranked.append((trio_rank_key(metrics, combo), combo))
        if ranked:
            top3 = list(min(ranked, key=lambda item: item[0])[1])
            top3_metrics = base.summarize_metric_rows(top3)
            top3_metrics["max_pairwise_tanimoto"] = float(base.max_pairwise_tanimoto(top3))
    return {
        "sample_pt": str(sample_pt.resolve()),
        "full_self_eval": str(full_self.resolve()),
        "full_target_eval": str(full_target.resolve()),
        "mean_metrics": mean_metrics,
        "top3_metrics": top3_metrics,
        "top3_names": [item["name"] for item in top3] if top3 is not None else [],
    }


def compare_metrics(candidate: Optional[Dict[str, float]], reference: Optional[Dict[str, float]]) -> Optional[dict]:
    if candidate is None or reference is None:
        return None
    checks = {
        "qed": float(candidate["qed"]) >= float(reference["qed"]),
        "sa": float(candidate["sa"]) >= float(reference["sa"]),
        "combined_score": float(candidate["combined_score"]) <= float(reference["combined_score"]),
        "combined_min": float(candidate["combined_min"]) <= float(reference["combined_min"]),
        "combined_dock": float(candidate["combined_dock"]) <= float(reference["combined_dock"]),
    }
    return {"all_pass": all(checks.values()), "checks": checks}


def render_report(args, payload: dict) -> None:
    base.write_json(args.report_json, payload)
    lines: List[str] = []
    lines.append("# fix4-dock Report")
    lines.append("")
    lines.append(f"- synergy idx: `{payload['synergy_idx']}`")
    lines.append(f"- pair: `{payload['pair']}`")
    lines.append(f"- run eval: `{payload['run_eval']}`")
    lines.append(f"- parent mode: `{payload['parent_mode']}`")
    lines.append(f"- anchor parents: `{payload['anchor_parent_count']}`")
    lines.append(f"- extra parents: `{payload['extra_parent_count']}`")
    lines.append(f"- selected reason: `{payload['selected_reason']}`")
    lines.append(f"- pointer path: `{payload['pointer_path']}`")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    for key, value in payload["counts"].items():
        lines.append(f"- {key.replace('_', ' ')}: `{value}`")
    lines.append("")
    lines.append("## Lane Composition")
    lines.append("")
    lines.append(f"- frontier: `{payload['frontier_lane_counts']}`")
    lines.append(f"- shortlist: `{payload['shortlist_composition']}`")
    lines.append(f"- final: `{payload['final_lane_counts']}`")
    lines.append("")
    lines.append("## Selected Trio")
    lines.append("")
    for item in payload["selected_candidate_summary"]:
        lines.append(
            f"- `{item['name']}` [{item['origin']}] lane `{item['source_lane']}` "
            f"QED `{item['qed']:.4f}` SA `{item['sa']:.4f}` score `{item['combined_score']:.4f}` "
            f"min `{item['combined_min']:.4f}` dock `{item['combined_dock']:.4f}`"
        )
    lines.append("")
    lines.extend(base.render_metric_table({
        "fix4_final": payload.get("final_official_metrics"),
        "dualdiff_mean": payload["dualdiff"]["mean_metrics"],
        "dualdiff_top3": payload["dualdiff"].get("top3_metrics"),
    }))
    lines.append("")
    lines.append("## Comparison")
    lines.append("")
    lines.append(f"- beats DualDiff mean: `{payload['beats_dualdiff_mean']}`")
    lines.append(f"- beats DualDiff top-3: `{payload['beats_dualdiff_top3']}`")
    lines.append("")
    lines.append("## Parent Selection Summary")
    lines.append("")
    for item in payload["parent_selection_summary"]:
        lines.append(
            f"- `{item['name']}` role `{item['role']}` mode `{item['mode']}` "
            f"QED `{item['qed']:.4f}` SA `{item['sa']:.4f}` min `{item['combined_min']}` score `{item['combined_score']}`"
        )
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    pair = (int(args.pair_idx1), int(args.pair_idx2))
    sample = torch.load(args.frontier_sample_pt, weights_only=False)
    base.require_keys(
        sample,
        args.frontier_sample_pt,
        ("v10_1d_parent_records", "v10_1d_frontier_records", "v10_1d_lane_summary"),
    )

    dualdiff = load_dualdiff_reference(args.synergy_idx)
    union_candidates = build_union_candidates(sample, cap=16)
    if len(union_candidates) < 3:
        raise RuntimeError(f"need at least 3 union candidates, found {len(union_candidates)}")

    union_payload = {
        "mols": [item["mol"] for item in union_candidates],
        "smiles": [item["smiles"] for item in union_candidates],
        "candidate_names": [item["name"] for item in union_candidates],
        "candidate_origins": [item["origin"] for item in union_candidates],
        "candidate_records_summary": [base.candidate_summary(item) for item in union_candidates],
        "lane_membership_summary": dict(sample.get("v10_1d_lane_summary", {})),
        "frontier_challenger_count": len(sample.get("v10_1d_frontier_records", [])),
        "frontier_incumbent_count": sum(1 for item in union_candidates if str(item["origin"]) in {"anchor", "incumbent"}),
        "selection_stage": "v10_1d_fix4_dock_union",
    }
    union_sample_pt = base.write_sample_pt(args.union_sample_root, pair, union_payload)

    union_score_self = args.union_score_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    union_score_target = args.union_score_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    shortlist_full_self = args.shortlist_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    shortlist_full_target = args.shortlist_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    rescue_full_self = args.rescue_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    rescue_full_target = args.rescue_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    final_score_self = args.final_score_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    final_score_target = args.final_score_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    final_full_self = args.final_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    final_full_target = args.final_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"

    env = None
    if args.run_eval:
        env = base.os.environ.copy()
        env["PYTHONPATH"] = f"{SMAN_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

        base.run_eval_suite(args.synergy_idx, args.vina_seed, len(union_candidates), env, args.union_sample_root, args.union_score_root, "vina_score")
        union_score_rows = base.parse_score_eval_rows(base.load_pickle(union_score_self), base.load_pickle(union_score_target))
        score_candidates = [
            official_score_candidate(union_candidates[int(row["sample_idx"])], row)
            for row in union_score_rows
            if int(row["sample_idx"]) < len(union_candidates)
        ]
        selection_mode = "official_shortlist_eval"
    else:
        score_candidates = [proxy_score_candidate(item) for item in union_candidates]
        selection_mode = "proxy_only"

    shortlist_candidates = choose_shortlist(score_candidates, limit=12)
    shortlist_payload = {
        "mols": [item["mol"] for item in shortlist_candidates],
        "smiles": [item["smiles"] for item in shortlist_candidates],
        "candidate_names": [item["name"] for item in shortlist_candidates],
        "candidate_origins": [item["origin"] for item in shortlist_candidates],
        "selection_stage": "v10_1d_fix4_dock_shortlist_full",
    }
    shortlist_sample_pt = base.write_sample_pt(args.shortlist_sample_root, pair, shortlist_payload)

    full_candidates: List[dict] = []
    full_self_by_union_index: Dict[int, dict] = {}
    full_target_by_union_index: Dict[int, dict] = {}
    rescue_candidates: List[dict] = []
    rescue_triggered = False

    if args.run_eval:
        base.run_eval_suite(args.synergy_idx, args.vina_seed, len(shortlist_candidates), env, args.shortlist_sample_root, args.shortlist_full_root, "vina_full")
        shortlist_full_rows = base.parse_eval_rows(base.load_pickle(shortlist_full_self), base.load_pickle(shortlist_full_target))
        full_candidates = [
            base.official_record_from_row(shortlist_candidates[int(row["sample_idx"])], row)
            for row in shortlist_full_rows
            if int(row["sample_idx"]) < len(shortlist_candidates)
        ]
        shortlist_full_self_rows = base.load_pickle(shortlist_full_self)
        shortlist_full_target_rows = base.load_pickle(shortlist_full_target)
        for idx, row in enumerate(shortlist_full_self_rows):
            if idx < len(shortlist_candidates):
                full_self_by_union_index[int(shortlist_candidates[idx]["union_index"])] = row
        for idx, row in enumerate(shortlist_full_target_rows):
            if idx < len(shortlist_candidates):
                full_target_by_union_index[int(shortlist_candidates[idx]["union_index"])] = row
    else:
        full_candidates = [full_proxy_candidate(item) for item in shortlist_candidates]

    if not shortlist_has_valid_trio(full_candidates):
        shortlisted_ids = {int(item["union_index"]) for item in shortlist_candidates}
        rescue_candidates = choose_rescue_candidates(score_candidates, shortlisted_ids, limit=3)
        if rescue_candidates:
            rescue_triggered = True
            rescue_payload = {
                "mols": [item["mol"] for item in rescue_candidates],
                "smiles": [item["smiles"] for item in rescue_candidates],
                "candidate_names": [item["name"] for item in rescue_candidates],
                "candidate_origins": [item["origin"] for item in rescue_candidates],
                "selection_stage": "v10_1d_fix4_dock_rescue_full",
            }
            base.write_sample_pt(args.rescue_sample_root, pair, rescue_payload)
            if args.run_eval:
                base.run_eval_suite(args.synergy_idx, args.vina_seed, len(rescue_candidates), env, args.rescue_sample_root, args.rescue_full_root, "vina_full")
                rescue_rows = base.parse_eval_rows(base.load_pickle(rescue_full_self), base.load_pickle(rescue_full_target))
                full_candidates.extend(
                    base.official_record_from_row(rescue_candidates[int(row["sample_idx"])], row)
                    for row in rescue_rows
                    if int(row["sample_idx"]) < len(rescue_candidates)
                )
                rescue_full_self_rows = base.load_pickle(rescue_full_self)
                rescue_full_target_rows = base.load_pickle(rescue_full_target)
                for idx, row in enumerate(rescue_full_self_rows):
                    if idx < len(rescue_candidates):
                        full_self_by_union_index[int(rescue_candidates[idx]["union_index"])] = row
                for idx, row in enumerate(rescue_full_target_rows):
                    if idx < len(rescue_candidates):
                        full_target_by_union_index[int(rescue_candidates[idx]["union_index"])] = row
            else:
                full_candidates.extend(full_proxy_candidate(item) for item in rescue_candidates)

    selected_candidates, selected_reason = choose_best_trio(full_candidates)
    selected_union_indices = [int(item["union_index"]) for item in selected_candidates]
    selected_metrics = base.summarize_metric_rows(selected_candidates)
    selected_metrics["max_pairwise_tanimoto"] = float(base.max_pairwise_tanimoto(selected_candidates))

    final_sample_payload = {
        "mols": [item["mol"] for item in selected_candidates],
        "smiles": [item["smiles"] for item in selected_candidates],
        "candidate_names": [item["name"] for item in selected_candidates],
        "candidate_origins": [item["origin"] for item in selected_candidates],
        "selection_summary": {
            "synergy_idx": int(args.synergy_idx),
            "pair": [pair[0], pair[1]],
            "selection_mode": selection_mode,
            "selected_reason": selected_reason,
            "selected_union_indices": selected_union_indices,
            "selected_candidate_names": [item["name"] for item in selected_candidates],
            "selected_candidate_origins": [item["origin"] for item in selected_candidates],
            "selected_official_metrics": selected_metrics,
        },
        "selection_stage": "v10_1d_fix4_dock_final_trio",
    }
    final_sample_pt = base.write_sample_pt(args.final_sample_root, pair, final_sample_payload)

    final_official_metrics = None
    if args.run_eval:
        union_score_self_rows = base.load_pickle(union_score_self)
        union_score_target_rows = base.load_pickle(union_score_target)
        base.write_pickle(final_score_self, [union_score_self_rows[idx] for idx in selected_union_indices])
        base.write_pickle(final_score_target, [union_score_target_rows[idx] for idx in selected_union_indices])
        base.write_pickle(final_full_self, [full_self_by_union_index[idx] for idx in selected_union_indices if idx in full_self_by_union_index])
        base.write_pickle(final_full_target, [full_target_by_union_index[idx] for idx in selected_union_indices if idx in full_target_by_union_index])
        final_official_metrics = base.maybe_summarize_eval(final_full_self, final_full_target)

    args.pointer_path.parent.mkdir(parents=True, exist_ok=True)
    args.pointer_path.write_text(str(final_sample_pt.resolve()) + "\n")

    report = {
        "synergy_idx": int(args.synergy_idx),
        "pair": [pair[0], pair[1]],
        "run_eval": bool(args.run_eval),
        "selection_mode": selection_mode,
        "parent_mode": str(sample.get("fix4_parent_mode", "")),
        "anchor_parent_count": int(sample.get("fix4_anchor_parent_count", 0)),
        "extra_parent_count": int(sample.get("fix4_extra_parent_count", 0)),
        "parent_selection_summary": list(sample.get("fix4_parent_selection_summary", [])),
        "pointer_path": str(args.pointer_path.resolve()),
        "frontier_sample_pt": str(args.frontier_sample_pt.resolve()),
        "union_sample_pt": str(union_sample_pt.resolve()),
        "shortlist_sample_pt": str(shortlist_sample_pt.resolve()),
        "final_sample_pt": str(final_sample_pt.resolve()),
        "selected_reason": selected_reason,
        "selected_union_indices": selected_union_indices,
        "selected_candidate_summary": [base.candidate_summary(item) for item in selected_candidates],
        "selected_official_metrics": selected_metrics,
        "final_official_metrics": final_official_metrics if final_official_metrics is not None else selected_metrics,
        "counts": {
            "union_pool": len(union_candidates),
            "shortlist_pool": len(shortlist_candidates),
            "rescue_pool": len(rescue_candidates),
            "full_pool": len(full_candidates),
        },
        "frontier_lane_counts": {
            key: int(value.get("count", 0))
            for key, value in dict(sample.get("v10_1d_lane_summary", {})).items()
            if key in {"dock_edit_lane", "chem_rescue_lane", "balanced_edit_lane", "restart_resample_lane"}
        },
        "shortlist_composition": shortlist_counts(shortlist_candidates),
        "final_lane_counts": {
            "dock": sum(1 for item in selected_candidates if str(item["source_lane"]) == "dock_edit_lane"),
            "balanced": sum(1 for item in selected_candidates if str(item["source_lane"]) == "balanced_edit_lane"),
            "chem": sum(1 for item in selected_candidates if str(item["source_lane"]) == "chem_rescue_lane"),
            "anchors_or_incumbents": sum(1 for item in selected_candidates if str(item["origin"]) in {"anchor", "incumbent"}),
        },
        "rescue_triggered": bool(rescue_triggered),
        "dualdiff": dualdiff,
    }
    report["beats_dualdiff_mean"] = compare_metrics(report["final_official_metrics"], dualdiff["mean_metrics"])
    report["beats_dualdiff_top3"] = compare_metrics(report["final_official_metrics"], dualdiff.get("top3_metrics"))
    render_report(args, report)


if __name__ == "__main__":
    main()
