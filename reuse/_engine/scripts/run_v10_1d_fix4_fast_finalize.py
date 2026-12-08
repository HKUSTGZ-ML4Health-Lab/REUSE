#!/usr/bin/env python
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import run_v10_1d_fix4_dock_finalize as src

base = src.base
SMAN_ROOT = src.SMAN_ROOT

HARD_QED_FLOOR = src.HARD_QED_FLOOR
HARD_SA_FLOOR = src.HARD_SA_FLOOR
GOOD_QED_FLOOR = src.GOOD_QED_FLOOR
GOOD_SA_FLOOR = src.GOOD_SA_FLOOR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synergy_idx", type=int, default=3000)
    parser.add_argument("--pair_idx1", type=int, default=346)
    parser.add_argument("--pair_idx2", type=int, default=128)
    parser.add_argument(
        "--frontier_sample_pt",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_fast_idx3000_frontier" / "346" / "128" / "sample.pt",
    )
    parser.add_argument(
        "--union_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_fast_idx3000_union",
    )
    parser.add_argument(
        "--shortlist_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_fast_idx3000_shortlist_full",
    )
    parser.add_argument(
        "--rescue_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_fast_idx3000_rescue_full",
    )
    parser.add_argument(
        "--final_sample_root",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman8_v10_1d_fix4_fast_idx3000_final",
    )
    parser.add_argument(
        "--union_score_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_fast_idx3000_union_vina_score",
    )
    parser.add_argument(
        "--shortlist_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_fast_idx3000_shortlist_vina_full",
    )
    parser.add_argument(
        "--rescue_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_fast_idx3000_rescue_vina_full",
    )
    parser.add_argument(
        "--final_score_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_fast_idx3000_final_vina_score",
    )
    parser.add_argument(
        "--final_full_root",
        type=Path,
        default=SMAN_ROOT / "outputs_eval" / "sman8_v10_1d_fix4_fast_idx3000_final_vina_full",
    )
    parser.add_argument(
        "--report_json",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_fix4_fast_idx3000_report.json",
    )
    parser.add_argument(
        "--report_md",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_fix4_fast_idx3000_report.md",
    )
    parser.add_argument(
        "--pointer_path",
        type=Path,
        default=SMAN_ROOT / "analysis" / "current_fix4_fast_idx3000.txt",
    )
    parser.add_argument(
        "--fix4_dock_report_json",
        type=Path,
        default=SMAN_ROOT / "analysis" / "v10_1d_fix4_dock_idx3000_report.json",
    )
    parser.add_argument("--sampler_started_at_unix", type=float, default=None)
    parser.add_argument("--sampler_elapsed_seconds", type=float, default=None)
    parser.add_argument("--finalize_started_at_unix", type=float, default=None)
    parser.add_argument("--run_eval", type=base.str2bool, default=True)
    parser.add_argument("--vina_seed", type=int, default=2021)
    return parser


def chemistry_admissible(record: dict) -> bool:
    return src.chemistry_admissible(record)


def choose_shortlist(score_candidates: Sequence[dict], limit: int = 8) -> List[dict]:
    eligible = [dict(item) for item in score_candidates if chemistry_admissible(item)]
    anchors = sorted(
        [item for item in eligible if str(item["origin"]) in {"anchor", "incumbent"}],
        key=src.shortlist_global_key,
    )
    balanced = sorted(
        [item for item in eligible if str(item["source_lane"]) == "balanced_edit_lane"],
        key=lambda item: src.lane_rank_key(item, "balanced_edit_lane"),
    )
    dock = sorted(
        [item for item in eligible if str(item["source_lane"]) == "dock_edit_lane"],
        key=lambda item: src.lane_rank_key(item, "dock_edit_lane"),
    )
    non_restart_global = sorted(
        [item for item in eligible if str(item["source_lane"]) != "restart_resample_lane"],
        key=src.shortlist_global_key,
    )
    global_pool = sorted(eligible, key=src.shortlist_global_key)

    selected: List[dict] = []
    selected_ids: set[int] = set()

    def add_from(pool: Sequence[dict], quota: int) -> None:
        for item in pool:
            if quota <= 0 or len(selected) >= limit:
                break
            idx = int(item["union_index"])
            if idx in selected_ids:
                continue
            selected.append(dict(item))
            selected_ids.add(idx)
            quota -= 1

    add_from(anchors, 2)
    add_from(balanced, 3)
    add_from(dock, 3)
    add_from(non_restart_global, limit - len(selected))
    if len(selected) < limit:
        add_from(global_pool, limit - len(selected))

    def remaining(pool: Sequence[dict]) -> List[dict]:
        return [dict(item) for item in pool if int(item["union_index"]) not in selected_ids]

    def replace_worst(predicate_bad, replacements: Sequence[dict]) -> None:
        nonlocal selected, selected_ids
        bad_indices = [idx for idx, item in enumerate(selected) if predicate_bad(item)]
        bad_indices.sort(key=lambda idx: src.shortlist_global_key(selected[idx]), reverse=True)
        for replacement in replacements:
            if not bad_indices:
                break
            idx = bad_indices.pop(0)
            selected_ids.discard(int(selected[idx]["union_index"]))
            selected[idx] = dict(replacement)
            selected_ids.add(int(replacement["union_index"]))

    counts = src.shortlist_counts(selected)
    if counts["balanced"] < 3:
        replace_worst(
            lambda item: str(item["source_lane"]) != "balanced_edit_lane" and str(item["origin"]) not in {"anchor", "incumbent"},
            remaining(balanced),
        )
    counts = src.shortlist_counts(selected)
    if counts["dock"] < 3:
        replace_worst(
            lambda item: str(item["source_lane"]) not in {"dock_edit_lane", "balanced_edit_lane"},
            remaining(dock),
        )
    counts = src.shortlist_counts(selected)
    if counts["sa_good"] < 3:
        replace_worst(
            lambda item: float(item["sa"]) < GOOD_SA_FLOOR,
            [item for item in remaining(global_pool) if float(item["sa"]) >= GOOD_SA_FLOOR],
        )
    counts = src.shortlist_counts(selected)
    if counts["qed_good"] < 3:
        replace_worst(
            lambda item: float(item["qed"]) < GOOD_QED_FLOOR,
            [item for item in remaining(global_pool) if float(item["qed"]) >= GOOD_QED_FLOOR],
        )

    selected.sort(key=src.shortlist_global_key)
    return selected[:limit]


def choose_best_trio(full_candidates: Sequence[dict]) -> Tuple[List[dict], str]:
    return src.choose_best_trio(full_candidates)


def shortlist_has_valid_trio(rows: Sequence[dict]) -> bool:
    try:
        choose_best_trio(rows)
        return True
    except RuntimeError:
        return False


def choose_rescue_candidates(score_candidates: Sequence[dict], shortlisted_ids: set[int], limit: int = 2) -> List[dict]:
    eligible = [
        dict(item)
        for item in score_candidates
        if int(item["union_index"]) not in shortlisted_ids and chemistry_admissible(item)
    ]
    balanced = sorted(
        [
            item
            for item in eligible
            if str(item["source_lane"]) == "balanced_edit_lane"
            and float(item["sa"]) >= GOOD_SA_FLOOR
            and float(item["qed"]) >= HARD_QED_FLOOR
        ],
        key=lambda item: src.lane_rank_key(item, "balanced_edit_lane"),
    )
    dock = sorted(
        [
            item
            for item in eligible
            if str(item["source_lane"]) == "dock_edit_lane"
            and float(item["sa"]) >= HARD_SA_FLOOR
            and float(item["qed"]) >= HARD_QED_FLOOR
        ],
        key=lambda item: src.lane_rank_key(item, "dock_edit_lane"),
    )
    selected: List[dict] = []
    selected_ids: set[int] = set()

    def add_one(pool: Sequence[dict]) -> None:
        for item in pool:
            idx = int(item["union_index"])
            if idx in selected_ids or len(selected) >= limit:
                continue
            selected.append(dict(item))
            selected_ids.add(idx)
            break

    add_one(balanced)
    add_one(dock)
    return selected[:limit]


def maybe_load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def format_seconds(seconds: Optional[float]) -> Optional[str]:
    if seconds is None or not math.isfinite(seconds):
        return None
    total = int(round(seconds))
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def compute_time_stats(args, frontier_sample_pt: Path) -> dict:
    frontier_mtime = frontier_sample_pt.stat().st_mtime if frontier_sample_pt.exists() else None
    now_ts = time.time()
    sampler_elapsed = None
    if args.sampler_elapsed_seconds is not None and math.isfinite(args.sampler_elapsed_seconds):
        sampler_elapsed = float(args.sampler_elapsed_seconds)
    elif args.sampler_started_at_unix is not None and frontier_mtime is not None:
        sampler_elapsed = max(0.0, float(frontier_mtime) - float(args.sampler_started_at_unix))
    finalize_elapsed = None
    if args.finalize_started_at_unix is not None:
        finalize_elapsed = max(0.0, float(now_ts) - float(args.finalize_started_at_unix))
    total_elapsed = None
    if sampler_elapsed is not None and finalize_elapsed is not None:
        total_elapsed = sampler_elapsed + finalize_elapsed
    return {
        "sampler_elapsed_seconds": sampler_elapsed,
        "sampler_elapsed_hms": format_seconds(sampler_elapsed),
        "finalize_elapsed_seconds": finalize_elapsed,
        "finalize_elapsed_hms": format_seconds(finalize_elapsed),
        "total_elapsed_seconds": total_elapsed,
        "total_elapsed_hms": format_seconds(total_elapsed),
    }


def compute_fix4_dock_reference(report_json: Path) -> Optional[dict]:
    payload = maybe_load_json(report_json)
    if payload is None:
        return None
    frontier_path = Path(payload["frontier_sample_pt"])
    report_path = report_json
    elapsed = None
    if frontier_path.exists() and report_path.exists():
        elapsed = max(0.0, report_path.stat().st_mtime - frontier_path.stat().st_mtime)
    return {
        "final_official_metrics": payload.get("final_official_metrics"),
        "counts": payload.get("counts"),
        "selected_reason": payload.get("selected_reason"),
        "elapsed_seconds": elapsed,
        "elapsed_hms": format_seconds(elapsed),
    }


def render_report(args, payload: dict) -> None:
    base.write_json(args.report_json, payload)
    lines: List[str] = []
    lines.append("# fix4-fast Report")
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
        "fix4_fast_final": payload.get("final_official_metrics"),
        "fix4_dock_final": (payload.get("fix4_dock") or {}).get("final_official_metrics"),
        "dualdiff_mean": payload["dualdiff"]["mean_metrics"],
        "dualdiff_top3": payload["dualdiff"].get("top3_metrics"),
    }))
    lines.append("")
    lines.append("## Time")
    lines.append("")
    time_stats = payload["time_stats"]
    lines.append(f"- fix4-fast sampler: `{time_stats.get('sampler_elapsed_hms')}`")
    lines.append(f"- fix4-fast finalize/eval: `{time_stats.get('finalize_elapsed_hms')}`")
    lines.append(f"- fix4-fast total: `{time_stats.get('total_elapsed_hms')}`")
    if payload.get("fix4_dock") is not None:
        lines.append(f"- fix4-dock total: `{payload['fix4_dock'].get('elapsed_hms')}`")
    lines.append("")
    lines.append("## Comparison")
    lines.append("")
    lines.append(f"- beats fix4-dock: `{payload.get('beats_fix4_dock')}`")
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


def compare_fast_to_fix4(candidate: Optional[Dict[str, float]], reference: Optional[Dict[str, float]]) -> Optional[dict]:
    if candidate is None or reference is None:
        return None
    checks = {
        "combined_dock": float(candidate["combined_dock"]) <= float(reference["combined_dock"]),
        "combined_min": float(candidate["combined_min"]) <= float(reference["combined_min"]),
        "combined_score": float(candidate["combined_score"]) <= float(reference["combined_score"]),
        "qed": float(candidate["qed"]) >= float(reference["qed"]),
        "sa": float(candidate["sa"]) >= float(reference["sa"]),
    }
    return {"all_pass": all(checks.values()), "checks": checks}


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

    dualdiff = src.load_dualdiff_reference(args.synergy_idx)
    fix4_dock = compute_fix4_dock_reference(args.fix4_dock_report_json)
    union_candidates = src.build_union_candidates(sample, cap=12)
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
        "selection_stage": "v10_1d_fix4_fast_union",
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
            src.official_score_candidate(union_candidates[int(row["sample_idx"])], row)
            for row in union_score_rows
            if int(row["sample_idx"]) < len(union_candidates)
        ]
        selection_mode = "official_shortlist_eval"
    else:
        score_candidates = [src.proxy_score_candidate(item) for item in union_candidates]
        selection_mode = "proxy_only"

    shortlist_candidates = choose_shortlist(score_candidates, limit=8)
    shortlist_payload = {
        "mols": [item["mol"] for item in shortlist_candidates],
        "smiles": [item["smiles"] for item in shortlist_candidates],
        "candidate_names": [item["name"] for item in shortlist_candidates],
        "candidate_origins": [item["origin"] for item in shortlist_candidates],
        "selection_stage": "v10_1d_fix4_fast_shortlist_full",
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
        full_candidates = [src.full_proxy_candidate(item) for item in shortlist_candidates]

    if not shortlist_has_valid_trio(full_candidates):
        shortlisted_ids = {int(item["union_index"]) for item in shortlist_candidates}
        rescue_candidates = choose_rescue_candidates(score_candidates, shortlisted_ids, limit=2)
        if rescue_candidates:
            rescue_triggered = True
            rescue_payload = {
                "mols": [item["mol"] for item in rescue_candidates],
                "smiles": [item["smiles"] for item in rescue_candidates],
                "candidate_names": [item["name"] for item in rescue_candidates],
                "candidate_origins": [item["origin"] for item in rescue_candidates],
                "selection_stage": "v10_1d_fix4_fast_rescue_full",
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
                full_candidates.extend(src.full_proxy_candidate(item) for item in rescue_candidates)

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
        "selection_stage": "v10_1d_fix4_fast_final_trio",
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

    time_stats = compute_time_stats(args, args.frontier_sample_pt)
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
        "shortlist_composition": src.shortlist_counts(shortlist_candidates),
        "final_lane_counts": {
            "dock": sum(1 for item in selected_candidates if str(item["source_lane"]) == "dock_edit_lane"),
            "balanced": sum(1 for item in selected_candidates if str(item["source_lane"]) == "balanced_edit_lane"),
            "chem": sum(1 for item in selected_candidates if str(item["source_lane"]) == "chem_rescue_lane"),
            "anchors_or_incumbents": sum(1 for item in selected_candidates if str(item["origin"]) in {"anchor", "incumbent"}),
        },
        "rescue_triggered": bool(rescue_triggered),
        "dualdiff": dualdiff,
        "fix4_dock": fix4_dock,
        "time_stats": time_stats,
    }
    report["beats_fix4_dock"] = compare_fast_to_fix4(report["final_official_metrics"], (fix4_dock or {}).get("final_official_metrics"))
    report["beats_dualdiff_mean"] = src.compare_metrics(report["final_official_metrics"], dualdiff["mean_metrics"])
    report["beats_dualdiff_top3"] = src.compare_metrics(report["final_official_metrics"], dualdiff.get("top3_metrics"))
    render_report(args, report)


if __name__ == "__main__":
    main()
