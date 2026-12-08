#!/usr/bin/env python
from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from rdkit import Chem
from rdkit import DataStructs

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SMAN_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SMAN_ROOT.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SMAN_ROOT) not in sys.path:
    sys.path.insert(0, str(SMAN_ROOT))

import run_v10_1d_finalize as base
import run_v10_1d_fix4_dock_finalize as dock
import run_v10_1d_fix4_fast_finalize as fast
import sman9_runtime_control as runtime
from utils.project_paths import case_for_idx, case_inputs
from dual_scripts.sample_for_pocket.sman8_dockfirst_compose_sample import (
    _molecule_summary_for_teacher as sampler_molecule_summary,
    _v10_1d_fingerprint as sampler_fingerprint,
    _v10_1d_lane_action_proposals as sampler_lane_action_proposals,
    _v10_1d_fallback_lane_action_proposals as sampler_fallback_lane_action_proposals,
    _v10_1d_max_heavy_degree as sampler_max_heavy_degree,
    _v10_1d_novelty_to_refs as sampler_novelty_to_refs,
    _v10_mol_descriptors as sampler_mol_descriptors,
)
from llm_prior.molecule_edit_factory import generate_products_from_action


HARD_QED_FLOOR = dock.HARD_QED_FLOOR
HARD_SA_FLOOR = dock.HARD_SA_FLOOR
GOOD_QED_FLOOR = dock.GOOD_QED_FLOOR
GOOD_SA_FLOOR = dock.GOOD_SA_FLOOR
DOCK_FAMILY_LANES = {"dock_edit_lane", "dock_family_boost_lane"}
UNION_CAP = 16
SHORTLIST_CAP = 12
RESCUE_CAP = 1
DOCK_FAMILY_BOOST_LIMIT = 3
CHEM_BALANCE_HINT = {
    "target_atom_count": None,
    "reference_stats": None,
    "oversize_atom_margin_ratio": 0.05,
    "qed_weight": 0.55,
    "sa_weight": 0.45,
    "lipinski_weight": 0.10,
    "qed_floor": 0.0,
    "sa_floor": 0.0,
    "mw_softcap": 480.0,
    "tpsa_softcap": 130.0,
    "logp_softcap": 5.5,
    "largest_ring_softcap": 8.0,
    "mw_penalty_weight": 0.20,
    "tpsa_penalty_weight": 0.16,
    "logp_penalty_weight": 0.08,
    "largest_ring_penalty_weight": 0.06,
    "macrocycle_penalty_weight": 0.16,
    "bridgehead_penalty_weight": 0.04,
    "spiro_penalty_weight": 0.03,
    "atom_penalty_weight": 0.10,
    "qed_floor_penalty_weight": 0.90,
    "sa_floor_penalty_weight": 0.90,
    "ref_band_weight": 0.0,
    "ref_band_tolerance": 0.10,
    "rank_weight": 0.60,
    "search_weight": 0.40,
    "rerank_weight": 0.60,
}
DOCK_BOOST_PARENT_LIMIT = 2
DOCK_BOOST_LEVEL1_PRODUCTS = 2
DOCK_BOOST_LEVEL2_PRODUCTS = 1
MAX_PAIRWISE_TANIMOTO = 0.85
SECOND_DOCK_MAX_GAP = 0.25
DOCK_REFINE_OP_ORDER = {
    "methyl_to_f": 0,
    "add_f": 1,
    "methyl_to_cl": 2,
    "add_cl": 3,
    "small_alkyl_trim": 4,
    "hydroxyl_to_f": 5,
    "terminal_oh_to_f": 6,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synergy_idx", type=int, default=3000)
    parser.add_argument("--pair_idx1", type=int, default=346)
    parser.add_argument("--pair_idx2", type=int, default=128)
    parser.add_argument("--validation_mode", choices=("quick", "formal"), default="quick")
    parser.add_argument("--selection_track", choices=("faithful", "diagnostic"), default="faithful")
    parser.add_argument(
        "--frontier_sample_pt",
        type=Path,
        default=SMAN_ROOT / "outputs" / "sman9_dockfinal_idx3000_frontier" / "346" / "128" / "sample.pt",
    )
    parser.add_argument("--union_sample_root", type=Path, default=SMAN_ROOT / "outputs" / "sman9_dockfinal_idx3000_union")
    parser.add_argument("--shortlist_sample_root", type=Path, default=SMAN_ROOT / "outputs" / "sman9_dockfinal_idx3000_shortlist_full")
    parser.add_argument("--rescue_sample_root", type=Path, default=SMAN_ROOT / "outputs" / "sman9_dockfinal_idx3000_rescue_full")
    parser.add_argument("--final_sample_root", type=Path, default=SMAN_ROOT / "outputs" / "sman9_dockfinal_idx3000_final")
    parser.add_argument("--union_score_root", type=Path, default=SMAN_ROOT / "outputs_eval" / "sman9_dockfinal_idx3000_union_vina_score")
    parser.add_argument("--shortlist_full_root", type=Path, default=SMAN_ROOT / "outputs_eval" / "sman9_dockfinal_idx3000_shortlist_vina_full")
    parser.add_argument("--rescue_full_root", type=Path, default=SMAN_ROOT / "outputs_eval" / "sman9_dockfinal_idx3000_rescue_vina_full")
    parser.add_argument("--final_score_root", type=Path, default=SMAN_ROOT / "outputs_eval" / "sman9_dockfinal_idx3000_final_vina_score")
    parser.add_argument("--final_full_root", type=Path, default=SMAN_ROOT / "outputs_eval" / "sman9_dockfinal_idx3000_final_vina_full")
    parser.add_argument("--report_json", type=Path, default=SMAN_ROOT / "analysis" / "sman9_dockfinal_idx3000_report.json")
    parser.add_argument("--report_md", type=Path, default=SMAN_ROOT / "analysis" / "sman9_dockfinal_idx3000_report.md")
    parser.add_argument("--pointer_path", type=Path, default=SMAN_ROOT / "analysis" / "current_sman9_dockfinal_idx3000.txt")
    parser.add_argument(
        "--historical_fast_report_json",
        type=Path,
        default=SMAN_ROOT / "analysis" / "sman9_final_fast_idx3000_report.json",
    )
    parser.add_argument("--run_id", type=str, default="")
    parser.add_argument("--run_registry_path", type=Path, default=SMAN_ROOT / "analysis" / "sman9_run_registry.sqlite3")
    parser.add_argument("--run_plan_json", type=Path, default=None)
    parser.add_argument("--difficulty_class", type=str, default="")
    parser.add_argument("--policy_profile", type=str, default="")
    parser.add_argument("--reference_profile", type=str, default="")
    parser.add_argument("--preset_name", type=str, default="")
    parser.add_argument("--archive_mode", type=str, default="")
    parser.add_argument("--sampler_started_at_unix", type=float, default=None)
    parser.add_argument("--sampler_elapsed_seconds", type=float, default=None)
    parser.add_argument("--finalize_started_at_unix", type=float, default=None)
    parser.add_argument("--run_eval", type=base.str2bool, default=True)
    parser.add_argument("--vina_seed", type=int, default=2021)
    return parser


def maybe_load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_expected_pair(synergy_idx: int) -> Optional[Tuple[int, int]]:
    return tuple(case_for_idx(synergy_idx)["pair"])


def git_snapshot() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def maybe_record_registry_event(args, stage: str, payload: dict) -> None:
    if not args.run_id:
        return
    runtime.record_event(args.run_registry_path, args.run_id, stage, payload)


def chemistry_admissible(record: dict) -> bool:
    return float(record["qed"]) >= HARD_QED_FLOOR and float(record["sa"]) >= HARD_SA_FLOOR


def summarize_lane_counts(items: Sequence[dict]) -> Dict[str, int]:
    counts = {
        "dock_family_boost": sum(1 for item in items if str(item["source_lane"]) == "dock_family_boost_lane"),
        "dock": sum(1 for item in items if str(item["source_lane"]) == "dock_edit_lane"),
        "balanced": sum(1 for item in items if str(item["source_lane"]) == "balanced_edit_lane"),
        "chem": sum(1 for item in items if str(item["source_lane"]) == "chem_rescue_lane"),
        "restart": sum(1 for item in items if str(item["source_lane"]) == "restart_resample_lane"),
        "anchors_or_incumbents": sum(1 for item in items if str(item["origin"]) in {"anchor", "incumbent"}),
    }
    counts["dock_family"] = counts["dock_family_boost"] + counts["dock"]
    return counts


def candidate_summary(record: dict) -> dict:
    out = base.candidate_summary(record)
    if base.finite_number(record.get("dual_high_aff")):
        out["dual_high_aff"] = float(record["dual_high_aff"])
    if base.finite_number(record.get("max_vina_dock")):
        out["max_vina_dock"] = float(record["max_vina_dock"])
    return out


def summarize_paper_metrics(rows: Sequence[dict]) -> Dict[str, float]:
    metrics = base.summarize_metric_rows(rows)
    dual_high_aff = None
    if rows and all(base.finite_number(row.get("dual_high_aff")) for row in rows):
        dual_high_aff = float(sum(float(row["dual_high_aff"]) for row in rows) / len(rows))
    max_vina_dock = None
    if rows and all(base.finite_number(row.get("max_vina_dock", row.get("combined_min"))) for row in rows):
        max_vina_dock = float(
            sum(float(row.get("max_vina_dock", row.get("combined_min"))) for row in rows) / len(rows)
        )
    max_tanimoto = float(base.max_pairwise_tanimoto(rows)) if len(rows) >= 2 else 0.0
    metrics["dual_high_aff"] = dual_high_aff
    metrics["max_vina_dock"] = max_vina_dock
    metrics["max_pairwise_tanimoto"] = max_tanimoto
    metrics["diversity"] = float(1.0 - max_tanimoto)
    return metrics


def compare_to_historical(candidate: Optional[Dict[str, float]], reference: Optional[Dict[str, float]]) -> Optional[dict]:
    if candidate is None or reference is None:
        return None
    checks = {
        "combined_dock": float(candidate["combined_dock"]) <= float(reference["combined_dock"]),
        "qed": float(candidate["qed"]) >= float(reference["qed"]),
        "sa": float(candidate["sa"]) >= float(reference["sa"]),
    }
    if base.finite_number(reference.get("dual_high_aff")) and base.finite_number(candidate.get("dual_high_aff")):
        checks["dual_high_aff"] = float(candidate["dual_high_aff"]) <= float(reference["dual_high_aff"])
    return {"all_pass": all(checks.values()), "checks": checks}


def official_score_candidate(candidate: dict, row: dict) -> dict:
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
        "qed": float(row["qed"]),
        "sa": float(row["sa"]),
        "combined_score": float(row["combined_score"]),
        "combined_min": float(row["combined_min"]),
        "max_vina_dock": float(row["combined_min"]),
        "proxy_combined_dock": float(candidate["proxy_combined_dock"]),
        "dual_high_aff": float(max(float(row["self_score"]), float(row["target2_score"]))),
    }


def proxy_score_candidate(candidate: dict) -> dict:
    proxy_dock = float(candidate["proxy_combined_dock"])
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
        "max_vina_dock": float(candidate["combined_min"]),
        "proxy_combined_dock": proxy_dock,
        "dual_high_aff": float(proxy_dock / 2.0),
    }


def official_full_candidate(candidate: dict, row: dict) -> dict:
    item = base.official_record_from_row(candidate, row)
    item["dual_high_aff"] = float(max(float(row["self_dock"]), float(row["target2_dock"])))
    item["max_vina_dock"] = float(item.get("combined_min", max(float(row["self_dock"]), float(row["target2_dock"]))))
    return item


def full_proxy_candidate(candidate: dict) -> dict:
    item = dict(candidate)
    item["combined_dock"] = float(candidate["proxy_combined_dock"])
    item["max_vina_dock"] = float(candidate.get("max_vina_dock", candidate.get("combined_min", item["combined_dock"])))
    if not base.finite_number(item.get("dual_high_aff")):
        item["dual_high_aff"] = float(item["combined_dock"] / 2.0)
    return item


def dock_rank_key(record: dict) -> Tuple[float, float, float, float, float, float, str]:
    return (
        float(record.get("proxy_combined_dock", record.get("combined_dock", 0.0))),
        float(record["dual_high_aff"]),
        -float(record["qed"]),
        -float(record["sa"]),
        -float(record.get("novelty_to_incumbents", 0.0)),
        float(record["combined_min"]),
        str(record["name"]),
    )


def dock_family_boost_rank_key(record: dict) -> Tuple[float, float, float, float, float, float, str]:
    return (
        float(record.get("proxy_combined_dock", record.get("combined_dock", 0.0))),
        float(record["dual_high_aff"]),
        float(DOCK_REFINE_OP_ORDER.get(str(record.get("edit_operation", "")), 99)),
        -float(record["qed"]),
        -float(record["sa"]),
        -float(record.get("novelty_to_dock_family", 0.0)),
        str(record["name"]),
    )


def balanced_rank_key(record: dict) -> Tuple[float, float, float, float, float, str]:
    return (
        float(record["dual_high_aff"]),
        -float(record["sa"]),
        -float(record["qed"]),
        float(record.get("proxy_combined_dock", record.get("combined_dock", 0.0))),
        -float(record.get("novelty_to_incumbents", 0.0)),
        str(record["name"]),
    )


def global_rank_key(record: dict) -> Tuple[float, float, float, float, float, str]:
    return (
        float(record["dual_high_aff"]),
        float(record.get("proxy_combined_dock", record.get("combined_dock", 0.0))),
        -float(record["qed"]),
        -float(record["sa"]),
        -float(record.get("novelty_to_incumbents", 0.0)),
        str(record["name"]),
    )


def shortlist_composition(records: Sequence[dict]) -> Dict[str, int]:
    counts = summarize_lane_counts(records)
    counts["sa_good"] = sum(1 for item in records if float(item["sa"]) >= GOOD_SA_FLOOR)
    counts["qed_good"] = sum(1 for item in records if float(item["qed"]) >= GOOD_QED_FLOOR)
    return counts


def frontier_dock_seed_rank_key(record: dict) -> Tuple[float, float, float, float, str]:
    dock_proxy = record.get("combined_dock")
    if not base.finite_number(dock_proxy):
        dock_proxy = record.get("combined_min")
    return (
        1e9 if not base.finite_number(dock_proxy) else float(dock_proxy),
        1e9 if not base.finite_number(record.get("combined_min")) else float(record.get("combined_min")),
        -float(record["qed"]),
        -float(record["sa"]),
        str(record["name"]),
    )


def build_dock_refine_candidates(sample: dict, base_union_candidates: Sequence[dict]) -> Tuple[List[dict], dict]:
    incumbent_parent_records = [
        dict(record)
        for record in list(sample.get("v10_1d_parent_records", []))
        if str(record.get("fix4_parent_role", "")) == "anchor" or bool(record.get("is_archive_incumbent", False))
    ]
    incumbent_fps = [sampler_fingerprint(record.get("mol")) for record in incumbent_parent_records]
    existing_canonical = {str(item.get("canonical_smiles", "")) for item in base_union_candidates}
    raw_dock_frontier = []
    raw_balanced_frontier = []
    for record in list(sample.get("v10_1d_frontier_records", [])):
        lane = str(record.get("source_lane"))
        if lane not in {"dock_edit_lane", "balanced_edit_lane"}:
            continue
        normalized = dock.normalize_frontier_candidate(record)
        if normalized is None:
            continue
        if lane == "dock_edit_lane":
            raw_dock_frontier.append((dict(record), normalized))
        else:
            raw_balanced_frontier.append((dict(record), normalized))
    raw_dock_frontier.sort(key=lambda item: frontier_dock_seed_rank_key(item[1]))
    raw_balanced_frontier.sort(key=lambda item: frontier_dock_seed_rank_key(item[1]))

    chosen_seeds: List[Tuple[dict, dict]] = []
    if raw_dock_frontier:
        chosen_seeds.append(raw_dock_frontier[0])
    seed_pair_tanimoto = None
    if len(chosen_seeds) < DOCK_BOOST_PARENT_LIMIT:
        seed1_fp = sampler_fingerprint(chosen_seeds[0][0].get("mol")) if chosen_seeds else None
        second_seed = None
        for raw_seed, normalized_seed in raw_dock_frontier[1:]:
            cand_fp = sampler_fingerprint(raw_seed.get("mol"))
            tanimoto = 0.0
            if seed1_fp is not None and cand_fp is not None:
                tanimoto = float(DataStructs.TanimotoSimilarity(seed1_fp, cand_fp))
            if tanimoto <= 0.70:
                second_seed = (raw_seed, normalized_seed)
                seed_pair_tanimoto = tanimoto
                break
        if second_seed is None and raw_balanced_frontier:
            second_seed = raw_balanced_frontier[0]
            cand_fp = sampler_fingerprint(second_seed[0].get("mol"))
            if seed1_fp is not None and cand_fp is not None:
                seed_pair_tanimoto = float(DataStructs.TanimotoSimilarity(seed1_fp, cand_fp))
        if second_seed is not None:
            chosen_seeds.append(second_seed)

    generated: List[dict] = []
    local_seen = set(existing_canonical)
    boost_counter = 0
    dock_family_fps = [sampler_fingerprint(item[0].get("mol")) for item in raw_dock_frontier[:4]]
    seed_kept_counts: Dict[str, int] = {}

    def candidate_from_product(
        raw_seed: dict,
        normalized_seed: dict,
        seed_mol,
        seed_summary: dict,
        seed_desc: dict,
        proposal: dict,
        product_mol,
        generation_stage: str,
    ) -> Optional[dict]:
        nonlocal boost_counter
        mol = product_mol
        summary = sampler_molecule_summary(mol, CHEM_BALANCE_HINT)
        canonical = base.canonical_smiles(mol)
        if mol is None or not summary or not canonical or canonical in local_seen:
            return None
        if float(summary.get("qed", 0.0)) < HARD_QED_FLOOR or float(summary.get("sa", 0.0)) < HARD_SA_FLOOR:
            return None
        seed_fp = seed_summary.get("fingerprint") or sampler_fingerprint(seed_mol)
        child_fp = summary.get("fingerprint") or sampler_fingerprint(mol)
        tanimoto = 0.0
        if seed_fp is not None and child_fp is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(seed_fp, child_fp))
        atom_delta = abs(int(summary.get("atom_count", 0)) - int(seed_summary.get("atom_count", 0)))
        ring_delta = abs(
            int(sampler_mol_descriptors(mol).get("ring_count", 0)) - int(seed_desc.get("ring_count", 0))
        )
        if atom_delta > 2 or tanimoto < 0.40 or tanimoto > 0.90 or ring_delta > 1:
            return None
        if int(sampler_max_heavy_degree(mol)) > int(sampler_max_heavy_degree(seed_mol)) + 1:
            return None
        local_seen.add(canonical)
        boost_counter += 1
        seed_dock = normalized_seed.get("combined_dock")
        if not base.finite_number(seed_dock):
            seed_dock = normalized_seed.get("combined_min")
        return {
            "name": f"dock_boost_{boost_counter:03d}",
            "source_lane": "dock_family_boost_lane",
            "origin": "challenger",
            "parent_role": "challenger",
            "mol": mol,
            "smiles": str(summary.get("smiles") or canonical),
            "canonical_smiles": canonical,
            "qed": float(summary["qed"]),
            "sa": float(summary["sa"]),
            "combined_score": float(normalized_seed.get("combined_score", 0.0)),
            "combined_min": float(normalized_seed.get("combined_min", normalized_seed.get("combined_score", 0.0))),
            "combined_dock": float(seed_dock) if base.finite_number(seed_dock) else None,
            "combined_bottleneck": (
                float(normalized_seed.get("combined_bottleneck"))
                if base.finite_number(normalized_seed.get("combined_bottleneck"))
                else None
            ),
            "proxy_combined_dock": float(seed_dock) if base.finite_number(seed_dock) else float(normalized_seed.get("combined_min", 0.0)),
            "novelty_to_incumbents": float(sampler_novelty_to_refs(child_fp, incumbent_fps)),
            "novelty_to_dock_family": float(sampler_novelty_to_refs(child_fp, dock_family_fps)),
            "dual_high_aff": float(seed_dock / 2.0) if base.finite_number(seed_dock) else float(normalized_seed.get("combined_min", 0.0) / 2.0),
            "boost_seed_name": str(normalized_seed["name"]),
            "boost_seed_lane": str(raw_seed.get("source_lane", "")),
            "boost_generation_stage": generation_stage,
            "edit_operation": str(proposal.get("edit_operation", "")),
            "edit_site_hint": str(proposal.get("edit_site_hint", "")),
            "edit_intent": str(proposal.get("edit_intent", "rescue_b")),
        }

    for raw_seed, normalized_seed in chosen_seeds[:DOCK_BOOST_PARENT_LIMIT]:
        seed_mol = raw_seed.get("mol")
        if seed_mol is None:
            continue
        seed_summary = dict(raw_seed.get("summary", {}))
        seed_desc = sampler_mol_descriptors(seed_mol)
        weak_target = str(raw_seed.get("parent_record", {}).get("weak_target", raw_seed.get("weak_target", "target_b")))
        proposals = sampler_lane_action_proposals(seed_mol, "dock_edit_lane", max_actions=4, weak_target=weak_target)
        if not proposals:
            proposals = sampler_fallback_lane_action_proposals(seed_mol, "dock_edit_lane", max_actions=4)
        level1_candidates: List[dict] = []
        for proposal in proposals:
            if len(level1_candidates) >= DOCK_BOOST_LEVEL1_PRODUCTS:
                break
            for product in generate_products_from_action(
                seed_mol,
                str(proposal.get("edit_site_hint", "")),
                str(proposal.get("edit_operation", "")),
                intent=str(proposal.get("edit_intent", "rescue_b")),
                max_products=1,
            ):
                candidate = candidate_from_product(
                    raw_seed,
                    normalized_seed,
                    seed_mol,
                    seed_summary,
                    seed_desc,
                    proposal,
                    product.get("mol"),
                    generation_stage="level1",
                )
                if candidate is not None:
                    level1_candidates.append(candidate)
                    generated.append(candidate)
                    break
        if level1_candidates:
            level1_candidates.sort(key=dock_family_boost_rank_key)
            best_level1 = level1_candidates[0]
            level2_parent_mol = best_level1.get("mol")
            if level2_parent_mol is not None:
                level2_proposals = sampler_lane_action_proposals(level2_parent_mol, "dock_edit_lane", max_actions=3, weak_target=weak_target)
                if not level2_proposals:
                    level2_proposals = sampler_fallback_lane_action_proposals(level2_parent_mol, "dock_edit_lane", max_actions=3)
                added = 0
                for proposal in level2_proposals:
                    if added >= DOCK_BOOST_LEVEL2_PRODUCTS:
                        break
                    for product in generate_products_from_action(
                        level2_parent_mol,
                        str(proposal.get("edit_site_hint", "")),
                        str(proposal.get("edit_operation", "")),
                        intent=str(proposal.get("edit_intent", "rescue_b")),
                        max_products=1,
                    ):
                        candidate = candidate_from_product(
                            raw_seed,
                            normalized_seed,
                            seed_mol,
                            seed_summary,
                            seed_desc,
                            proposal,
                            product.get("mol"),
                            generation_stage="level2",
                        )
                        if candidate is not None:
                            generated.append(candidate)
                            added += 1
                            break
    generated.sort(key=dock_family_boost_rank_key)
    kept: List[dict] = []
    per_seed_kept: Dict[str, int] = {}
    for item in generated:
        seed_name = str(item.get("boost_seed_name", ""))
        if per_seed_kept.get(seed_name, 0) >= 2:
            continue
        kept.append(item)
        per_seed_kept[seed_name] = per_seed_kept.get(seed_name, 0) + 1
        if len(kept) >= DOCK_FAMILY_BOOST_LIMIT:
            break
    seed_info = {
        "seed_a": None,
        "seed_b": None,
        "seed_pair_tanimoto": seed_pair_tanimoto,
        "boost_family_count": len({str(item.get("boost_seed_name", "")) for item in kept}),
    }
    def seed_proxy_dock(normalized_seed: dict) -> Optional[float]:
        dock_value = normalized_seed.get("combined_dock")
        if base.finite_number(dock_value):
            return float(dock_value)
        min_value = normalized_seed.get("combined_min")
        if base.finite_number(min_value):
            return float(min_value)
        return None

    if chosen_seeds:
        seed_info["seed_a"] = {
            "name": str(chosen_seeds[0][1].get("name")),
            "lane": str(chosen_seeds[0][0].get("source_lane")),
            "proxy_dock": seed_proxy_dock(chosen_seeds[0][1]),
        }
    if len(chosen_seeds) > 1:
        seed_info["seed_b"] = {
            "name": str(chosen_seeds[1][1].get("name")),
            "lane": str(chosen_seeds[1][0].get("source_lane")),
            "proxy_dock": seed_proxy_dock(chosen_seeds[1][1]),
        }
    return kept, seed_info


def union_candidate_rank(record: dict) -> Tuple[int, float, float, float, float, str]:
    lane_priority = {
        "dock_family_boost_lane": 0,
        "dock_edit_lane": 1,
        "balanced_edit_lane": 2,
        "chem_rescue_lane": 3,
        "restart_resample_lane": 4,
        "anchor_parent": 5,
    }
    dock_proxy = record.get("proxy_combined_dock", record.get("combined_dock", record.get("combined_min", 0.0)))
    min_proxy = record.get("combined_min")
    return (
        int(lane_priority.get(str(record.get("source_lane", "")), 9)),
        1e9 if not base.finite_number(dock_proxy) else float(dock_proxy),
        1e9 if not base.finite_number(min_proxy) else float(min_proxy),
        -float(record.get("qed", 0.0)),
        -float(record.get("sa", 0.0)),
        str(record.get("name", "")),
    )


def build_raw_sample_union_fallback(sample: dict, existing: Sequence[dict], needed: int) -> List[dict]:
    if needed <= 0:
        return []
    existing_canonical = {str(item.get("canonical_smiles", "")) for item in existing if str(item.get("canonical_smiles", ""))}
    fallback: List[dict] = []
    mols = list(sample.get("mols") or [])
    smiles_list = list(sample.get("smiles") or [])
    for idx, mol in enumerate(mols):
        if mol is None:
            continue
        canonical = base.canonical_smiles(mol)
        if not canonical or canonical in existing_canonical:
            continue
        smiles = smiles_list[idx] if idx < len(smiles_list) and smiles_list[idx] else canonical
        fallback.append(
            {
                "name": f"raw_sample_{idx:03d}",
                "source_lane": "raw_sample_lane",
                "origin": "raw_sample",
                "parent_role": "challenger",
                "mol": mol,
                "smiles": smiles,
                "canonical_smiles": canonical,
                "qed": 0.0,
                "sa": 0.0,
                "combined_score": 0.0,
                "combined_min": 0.0,
                "proxy_combined_dock": 0.0,
                "novelty_to_incumbents": 1.0,
            }
        )
        existing_canonical.add(canonical)
        if len(fallback) >= needed:
            break
    return fallback


def build_anchor_union_fallback(pair: Tuple[int, int], existing: Sequence[dict], needed: int) -> List[dict]:
    if needed <= 0:
        return []
    existing_canonical = {str(item.get("canonical_smiles", "")) for item in existing if str(item.get("canonical_smiles", ""))}
    asset_dir = Path(case_inputs())
    anchor_specs = [
        ("anchor_1_fallback", asset_dir / "anchor_mol_1.sdf"),
        ("anchor_2_fallback", asset_dir / "anchor_mol_2.sdf"),
        ("anchor_1_transformed_fallback", asset_dir / "anchor_mol_1_transformed.sdf"),
    ]
    fallback: List[dict] = []
    for name, path in anchor_specs:
        if not path.exists():
            continue
        mol = Chem.SDMolSupplier(str(path), removeHs=False)[0]
        if mol is None:
            continue
        canonical = base.canonical_smiles(mol)
        if not canonical or canonical in existing_canonical:
            continue
        fallback.append(
            {
                "name": name,
                "source_lane": "anchor_parent",
                "origin": "anchor",
                "parent_role": "anchor",
                "mol": mol,
                "smiles": canonical,
                "canonical_smiles": canonical,
                "qed": 0.0,
                "sa": 0.0,
                "combined_score": 0.0,
                "combined_min": 0.0,
                "proxy_combined_dock": 0.0,
                "novelty_to_incumbents": 0.0,
            }
        )
        existing_canonical.add(canonical)
        if len(fallback) >= needed:
            break
    return fallback


def build_duplicate_union_fallback(existing: Sequence[dict], needed: int) -> List[dict]:
    if needed <= 0:
        return []
    pool = [dict(item) for item in existing if item.get("mol") is not None]
    fallback: List[dict] = []
    if not pool:
        return fallback
    cursor = 0
    while len(fallback) < needed:
        seed = dict(pool[cursor % len(pool)])
        seed["name"] = f"{seed.get('name', 'candidate')}_dup{len(fallback)+1}"
        seed["source_lane"] = str(seed.get("source_lane") or "duplicate_lane")
        seed["origin"] = "duplicate_fallback"
        fallback.append(seed)
        cursor += 1
    return fallback


def build_union_candidates_with_refine(sample: dict, pair: Tuple[int, int], cap: int = UNION_CAP) -> Tuple[List[dict], dict]:
    base_union = dock.build_union_candidates(sample, cap=9999)
    anchors = [dict(item) for item in base_union if str(item.get("origin")) in {"anchor", "incumbent"}][:3]
    challengers = [dict(item) for item in base_union if str(item.get("origin")) not in {"anchor", "incumbent"}]
    refinements, boost_seed_info = build_dock_refine_candidates(sample, base_union)
    ordered = list(anchors) + list(refinements) + sorted(challengers, key=union_candidate_rank)
    deduped: List[dict] = []
    seen: set[str] = set()
    per_seed_counts: Dict[str, int] = {}
    for item in ordered:
        canonical = str(item.get("canonical_smiles", ""))
        if not canonical or canonical in seen:
            continue
        if str(item.get("source_lane")) == "dock_family_boost_lane":
            seed_name = str(item.get("boost_seed_name", ""))
            if per_seed_counts.get(seed_name, 0) >= 2:
                continue
            per_seed_counts[seed_name] = per_seed_counts.get(seed_name, 0) + 1
        seen.add(canonical)
        deduped.append(dock.normalize_union_candidate(item) if "proxy_combined_dock" not in item else dict(item))
        if len(deduped) >= cap:
            break
    if len(deduped) < min(3, cap):
        needed = min(3, cap) - len(deduped)
        deduped.extend(build_raw_sample_union_fallback(sample, deduped, needed))
    if len(deduped) < min(3, cap):
        needed = min(3, cap) - len(deduped)
        deduped.extend(build_anchor_union_fallback(pair, deduped, needed))
    if len(deduped) < min(3, cap):
        needed = min(3, cap) - len(deduped)
        deduped.extend(build_duplicate_union_fallback(deduped, needed))
    for idx, record in enumerate(deduped):
        record["union_index"] = int(idx)
    boost_seed_info["union_boost_count"] = sum(1 for item in deduped if str(item.get("source_lane")) == "dock_family_boost_lane")
    boost_seed_info["union_raw_sample_count"] = sum(1 for item in deduped if str(item.get("source_lane")) == "raw_sample_lane")
    boost_seed_info["union_anchor_fallback_count"] = sum(1 for item in deduped if str(item.get("source_lane")) == "anchor_parent")
    boost_seed_info["union_duplicate_fallback_count"] = sum(1 for item in deduped if str(item.get("origin")) == "duplicate_fallback")
    return deduped, boost_seed_info


def choose_shortlist(score_candidates: Sequence[dict], limit: int = 12) -> Tuple[List[dict], dict]:
    eligible = [dict(item) for item in score_candidates if chemistry_admissible(item)]
    relaxed_source = False
    relaxed_fill_count = 0
    relaxed_reason = None
    if not eligible:
        eligible = [
            dict(item)
            for item in score_candidates
            if base.finite_number(item.get("proxy_combined_dock", item.get("combined_dock")))
        ]
        eligible.sort(key=global_rank_key)
        relaxed_source = True
        relaxed_reason = "no_chemistry_admissible_score_candidates"
    ordered = sorted(eligible, key=dock_rank_key)
    selected: List[dict] = []
    selected_ids: set[int] = set()
    for item in ordered:
        if len(selected) >= limit:
            break
        idx = int(item["union_index"])
        if idx in selected_ids:
            continue
        if str(item["origin"]) in {"anchor", "incumbent"} and any(
            str(existing["origin"]) in {"anchor", "incumbent"} for existing in selected
        ):
            continue
        selected.append(dict(item))
        selected_ids.add(idx)
    if len(selected) < min(3, len(eligible)):
        relaxed_pool = sorted(
            [
                dict(item)
                for item in score_candidates
                if int(item["union_index"]) not in selected_ids
                and base.finite_number(item.get("proxy_combined_dock", item.get("combined_dock")))
            ],
            key=global_rank_key,
        )
        while len(selected) < min(3, max(3, len(score_candidates))) and relaxed_pool:
            item = relaxed_pool.pop(0)
            selected.append(dict(item))
            selected_ids.add(int(item["union_index"]))
            relaxed_fill_count += 1
            relaxed_source = True
        if relaxed_fill_count and relaxed_reason is None:
            relaxed_reason = "shortlist_topped_up_with_relaxed_candidates"
    counts = shortlist_composition(selected)
    constraints = {
        "balanced_target_met": False,
        "dock_family_cap_met": True,
        "anchor_cap_met": bool(counts["anchors_or_incumbents"] <= 1),
        "boost_present_met": True,
    }
    selected.sort(key=dock_rank_key)
    return selected[:limit], {
        "balanced_replacement_count": 0,
        "shortlist_dock_family_total": int(counts["dock_family"]),
        "shortlist_constraints": constraints,
        "relaxed_source": bool(relaxed_source),
        "relaxed_fill_count": int(relaxed_fill_count),
        "relaxed_reason": relaxed_reason,
    }


def second_dock_is_strong(rows: Sequence[dict]) -> bool:
    dock_family = [
        item
        for item in rows
        if str(item.get("source_lane")) in DOCK_FAMILY_LANES and base.finite_number(item.get("combined_dock"))
    ]
    if len(dock_family) < 2:
        return True
    sorted_docks = sorted(float(item["combined_dock"]) for item in dock_family)
    return float(sorted_docks[1] - sorted_docks[0]) <= SECOND_DOCK_MAX_GAP


def trio_structure_ok(rows: Sequence[dict], mode: str) -> bool:
    if any(not chemistry_admissible(item) for item in rows):
        return False
    if float(base.max_pairwise_tanimoto(rows)) > MAX_PAIRWISE_TANIMOTO:
        return False
    return True


def trio_rank_key(metrics: Dict[str, float], rows: Sequence[dict]) -> Tuple[float, float, float, float, float, float, float, Tuple[str, ...]]:
    return (
        float(metrics["combined_dock"]),
        float(metrics["dual_high_aff"]) if base.finite_number(metrics.get("dual_high_aff")) else math.inf,
        -float(metrics["qed"]),
        -float(metrics["sa"]),
        float(base.max_pairwise_tanimoto(rows)),
        float(metrics["combined_min"]),
        float(metrics["combined_score"]),
        tuple(sorted(str(item["name"]) for item in rows)),
    )


def diagnostic_candidate_ok(record: dict) -> bool:
    smiles = str(record.get("canonical_smiles") or record.get("smiles") or "").strip()
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return mol is not None and all(
        base.finite_number(record.get(key))
        for key in ("combined_dock", "max_vina_dock", "qed", "sa")
    )


def diagnostic_rank_key(record: dict) -> Tuple[float, float, float, float, str]:
    return (
        float(record["combined_dock"]),
        float(record["max_vina_dock"]),
        -float(record["qed"]),
        -float(record["sa"]),
        str(record.get("name", "")),
    )


def choose_diagnostic_top3(full_candidates: Sequence[dict]) -> Tuple[List[dict], str]:
    ranked = [dict(item) for item in full_candidates if diagnostic_candidate_ok(item)]
    if len(ranked) < 3:
        raise RuntimeError(f"need at least 3 evaluable candidates for diagnostic track, found {len(ranked)}")
    ranked.sort(key=diagnostic_rank_key)
    selected = ranked[:3]
    reason = "diagnostic_forced_top3" if any(bool(item.get("diagnostic_forced_fill")) for item in selected) else "diagnostic_top3"
    return selected, reason


def choose_best_trio(full_candidates: Sequence[dict], selection_track: str = "faithful") -> Tuple[List[dict], str]:
    if selection_track == "diagnostic":
        return choose_diagnostic_top3(full_candidates)
    candidates = [dict(item) for item in full_candidates if chemistry_admissible(item)]
    if len(candidates) < 3:
        relaxed_candidates = [dict(item) for item in full_candidates if base.finite_number(item.get("combined_dock"))]
        if len(relaxed_candidates) < 3:
            raise RuntimeError(f"need at least 3 admissible candidates, found {len(candidates)}")
        ranked = sorted(
            relaxed_candidates,
            key=lambda item: (
                float(item.get("combined_dock", 1e9)),
                float(item.get("dual_high_aff", 1e9)) if base.finite_number(item.get("dual_high_aff")) else 1e9,
                -float(item.get("qed", 0.0)),
                -float(item.get("sa", 0.0)),
                str(item.get("name", "")),
            ),
        )
        return ranked[:3], "forced_top3_relaxed"
    ranked = []
    for combo in itertools.combinations(candidates, 3):
        if not trio_structure_ok(combo, "dock_first"):
            continue
        metrics = summarize_paper_metrics(combo)
        ranked.append((trio_rank_key(metrics, combo), combo))
    if ranked:
        return list(min(ranked, key=lambda item: item[0])[1]), "dock_first"
    fallback = []
    for combo in itertools.combinations(candidates, 3):
        if any(not chemistry_admissible(item) for item in combo):
            continue
        if float(base.max_pairwise_tanimoto(combo)) > 0.85:
            continue
        metrics = summarize_paper_metrics(combo)
        fallback.append((trio_rank_key(metrics, combo), combo))
    if not fallback:
        raise RuntimeError("no admissible trio after chemistry floors and tanimoto cap")
    return list(min(fallback, key=lambda item: item[0])[1]), "fallback"


def shortlist_has_valid_trio(rows: Sequence[dict], selection_track: str = "faithful") -> bool:
    try:
        choose_best_trio(rows, selection_track=selection_track)
        return True
    except RuntimeError:
        return False


def supplement_diagnostic_candidates(full_candidates: Sequence[dict], score_candidates: Sequence[dict]) -> List[dict]:
    if len(full_candidates) >= 3:
        return [dict(item) for item in full_candidates]
    supplemented = [dict(item) for item in full_candidates]
    existing_ids = {int(item["union_index"]) for item in supplemented if item.get("union_index") is not None}
    extras = []
    for item in score_candidates:
        if int(item["union_index"]) in existing_ids:
            continue
        candidate = full_proxy_candidate(item)
        if diagnostic_candidate_ok(candidate):
            candidate["diagnostic_forced_fill"] = True
            extras.append(candidate)
    extras.sort(key=diagnostic_rank_key)
    supplemented.extend(extras[: max(0, 3 - len(supplemented))])
    return supplemented


def choose_rescue_candidates(score_candidates: Sequence[dict], shortlisted_ids: set[int], shortlisted_rows: Sequence[dict], limit: int = 1) -> List[dict]:
    if limit <= 0:
        return []
    eligible = [
        dict(item)
        for item in score_candidates
        if int(item["union_index"]) not in shortlisted_ids
        and chemistry_admissible(item)
        and str(item["origin"]) not in {"anchor", "incumbent"}
    ]
    pool = sorted(eligible, key=dock_rank_key)
    return [dict(pool[0])] if pool else []


def second_dock_gap(rows: Sequence[dict]) -> Optional[dict]:
    dock_family = [
        item
        for item in rows
        if str(item.get("source_lane")) in DOCK_FAMILY_LANES and base.finite_number(item.get("combined_dock"))
    ]
    if len(dock_family) < 2:
        return None
    sorted_rows = sorted(dock_family, key=lambda item: float(item["combined_dock"]))
    best = float(sorted_rows[0]["combined_dock"])
    second = float(sorted_rows[1]["combined_dock"])
    return {
        "best_name": str(sorted_rows[0]["name"]),
        "second_name": str(sorted_rows[1]["name"]),
        "best_dock": best,
        "second_dock": second,
        "gap": float(second - best),
    }


def top_full_dock_triads(full_candidates: Sequence[dict], limit: int = 5) -> List[dict]:
    candidates = [dict(item) for item in full_candidates if chemistry_admissible(item)]
    ranked = []
    for combo in itertools.combinations(candidates, 3):
        if float(base.max_pairwise_tanimoto(combo)) > MAX_PAIRWISE_TANIMOTO:
            continue
        metrics = summarize_paper_metrics(combo)
        ranked.append((
            (
                float(metrics["combined_dock"]),
                float(metrics["dual_high_aff"]) if base.finite_number(metrics.get("dual_high_aff")) else math.inf,
                -float(metrics["qed"]),
                -float(metrics["sa"]),
            ),
            combo,
            metrics,
        ))
    ranked.sort(key=lambda item: item[0])
    out = []
    for _, combo, metrics in ranked[:limit]:
        out.append({
            "names": [str(item["name"]) for item in combo],
            "lanes": [str(item["source_lane"]) for item in combo],
            "metrics": metrics,
        })
    return out


def top_boost_triads(full_candidates: Sequence[dict], limit: int = 5) -> List[dict]:
    candidates = [dict(item) for item in full_candidates if chemistry_admissible(item)]
    ranked = []
    for combo in itertools.combinations(candidates, 3):
        if not any(str(item.get("source_lane")) == "dock_family_boost_lane" for item in combo):
            continue
        if float(base.max_pairwise_tanimoto(combo)) > MAX_PAIRWISE_TANIMOTO:
            continue
        metrics = summarize_paper_metrics(combo)
        ranked.append(((float(metrics["combined_dock"]), float(metrics["dual_high_aff"]) if base.finite_number(metrics.get("dual_high_aff")) else math.inf), combo, metrics))
    ranked.sort(key=lambda item: item[0])
    out = []
    for _, combo, metrics in ranked[:limit]:
        out.append({
            "names": [str(item["name"]) for item in combo],
            "lanes": [str(item["source_lane"]) for item in combo],
            "metrics": metrics,
        })
    return out


def tier1_ranked_trios(full_candidates: Sequence[dict], limit: int = 5) -> List[dict]:
    candidates = [dict(item) for item in full_candidates if chemistry_admissible(item)]
    ranked = []
    for combo in itertools.combinations(candidates, 3):
        if not trio_structure_ok(combo, "tier1_1boost_1dock_1balanced"):
            continue
        metrics = summarize_paper_metrics(combo)
        ranked.append((trio_rank_key(metrics, combo), combo, metrics))
    ranked.sort(key=lambda item: item[0])
    out = []
    for _, combo, metrics in ranked[:limit]:
        out.append({
            "names": [str(item["name"]) for item in combo],
            "lanes": [str(item["source_lane"]) for item in combo],
            "metrics": metrics,
        })
    return out


def dualdiff_candidate_from_row(idx: int, mol, smiles: str, row: dict) -> dict:
    return {
        "union_index": idx,
        "name": f"dualdiff_{idx:03d}",
        "source_lane": "dualdiff",
        "origin": "dualdiff",
        "mol": mol,
        "smiles": smiles,
        "canonical_smiles": base.canonical_smiles(mol),
        "qed": float(row["qed"]),
        "sa": float(row["sa"]),
        "combined_score": float(row["combined_score"]),
        "combined_min": float(row["combined_min"]),
        "combined_dock": float(row["combined_dock"]),
        "max_vina_dock": float(row["combined_min"]),
        "dual_high_aff": float(max(float(row["self_dock"]), float(row["target2_dock"]))),
    }


def choose_reference_top3(candidates: Sequence[dict]) -> Optional[List[dict]]:
    admissible = [dict(item) for item in candidates if chemistry_admissible(item)]
    if len(admissible) < 3:
        return None
    ranked = []
    for combo in itertools.combinations(admissible, 3):
        if float(base.max_pairwise_tanimoto(combo)) > 0.85:
            continue
        metrics = summarize_paper_metrics(combo)
        rank = (
            float(metrics["combined_dock"]),
            float(metrics["dual_high_aff"]) if base.finite_number(metrics.get("dual_high_aff")) else math.inf,
            -float(metrics["qed"]),
            -float(metrics["sa"]),
            float(base.max_pairwise_tanimoto(combo)),
            tuple(sorted(str(item["name"]) for item in combo)),
        )
        ranked.append((rank, combo))
    if not ranked:
        return None
    return list(min(ranked, key=lambda item: item[0])[1])


def compare_paper_metrics(candidate: Optional[Dict[str, float]], reference: Optional[Dict[str, float]]) -> Optional[dict]:
    if candidate is None or reference is None:
        return None
    checks = {
        "qed": float(candidate["qed"]) >= float(reference["qed"]),
        "sa": float(candidate["sa"]) >= float(reference["sa"]),
        "combined_dock": float(candidate["combined_dock"]) <= float(reference["combined_dock"]),
    }
    if base.finite_number(reference.get("dual_high_aff")) and base.finite_number(candidate.get("dual_high_aff")):
        checks["dual_high_aff"] = float(candidate["dual_high_aff"]) <= float(reference["dual_high_aff"])
    if base.finite_number(reference.get("diversity")) and base.finite_number(candidate.get("diversity")):
        checks["diversity"] = float(candidate["diversity"]) >= float(reference["diversity"])
    return {"all_pass": all(checks.values()), "checks": checks}


def render_report(args, payload: dict) -> None:
    base.write_json(args.report_json, payload)
    def fmt_num(value) -> str:
        if value is None:
            return "nan"
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "nan"

    lines: List[str] = []
    lines.append("# SMAN-final All-Hard Report")
    lines.append("")
    lines.append(f"- synergy idx: `{payload['synergy_idx']}`")
    lines.append(f"- pair: `{payload['pair']}`")
    lines.append(f"- validation mode: `{payload['validation_mode']}`")
    lines.append(f"- run eval: `{payload['run_eval']}`")
    lines.append(f"- parent mode: `{payload['parent_mode']}`")
    lines.append(f"- archive mode: `{payload.get('archive_mode')}`")
    lines.append(f"- difficulty class: `{payload.get('difficulty_class')}`")
    lines.append(f"- effective difficulty class: `{payload.get('effective_difficulty_class')}`")
    lines.append(f"- policy profile: `{payload.get('policy_profile')}`")
    lines.append(f"- preset name: `{payload.get('preset_name')}`")
    lines.append(f"- preset source: `{payload.get('preset_source')}`")
    lines.append(f"- reference profile: `{payload.get('reference_profile')}`")
    lines.append(f"- run id: `{payload.get('run_id')}`")
    lines.append(f"- code snapshot: `{payload.get('code_snapshot')}`")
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
    lines.append(f"- union: `{payload['union_lane_counts']}`")
    lines.append(f"- shortlist: `{payload['shortlist_composition']}`")
    lines.append(f"- shortlist anchors_or_incumbents: `{payload['shortlist_composition'].get('anchors_or_incumbents')}`")
    lines.append(f"- shortlist constraints: `{payload.get('shortlist_constraints')}`")
    lines.append(f"- full pool: `{payload['full_pool_composition']}`")
    lines.append(f"- final: `{payload['final_lane_counts']}`")
    lines.append("")
    lines.append("## Memory Controller")
    lines.append("")
    lines.append(f"- pair memory hit count: `{payload.get('pair_memory_hit_count')}`")
    lines.append(f"- pair memory upgrade applied: `{payload.get('pair_memory_upgrade_applied')}`")
    lines.append(f"- preset decision trace: `{payload.get('preset_decision_trace')}`")
    lines.append("")
    lines.append("## Selected Trio")
    lines.append("")
    for item in payload["selected_candidate_summary"]:
        lines.append(
            f"- `{item['name']}` [{item['origin']}] lane `{item['source_lane']}` "
            f"QED `{fmt_num(item.get('qed'))}` SA `{fmt_num(item.get('sa'))}` "
            f"dual-high-aff `{fmt_num(item.get('dual_high_aff'))}` dock `{fmt_num(item.get('combined_dock'))}` "
            f"score `{fmt_num(item.get('combined_score'))}` min `{fmt_num(item.get('combined_min'))}`"
        )
    lines.append("")
    lines.append("## Paper Metrics")
    lines.append("")
    lines.append("| method | QED | SA | Dual High Aff. | Diversity | combined full dock |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, metrics in (
        ("sman10_dockfinal", payload.get("final_official_metrics")),
        ("historical_sman10_fast", payload.get("historical_fast_metrics")),
        ("dualdiff_mean", (payload.get("dualdiff") or {}).get("mean_metrics")),
        ("dualdiff_top3", (payload.get("dualdiff") or {}).get("top3_metrics")),
    ):
        if metrics is None:
            continue
        lines.append(
            f"| {label} | {fmt_num(metrics.get('qed'))} | {fmt_num(metrics.get('sa'))} | "
            f"{fmt_num(metrics.get('dual_high_aff'))} | {fmt_num(metrics.get('diversity'))} | "
            f"{fmt_num(metrics.get('combined_dock'))} |"
        )
    lines.append("")
    lines.append("## Secondary Metrics")
    lines.append("")
    lines.extend(base.render_metric_table({
        "sman9_dockfinal": payload.get("final_official_metrics"),
        "historical_sman9_fast": payload.get("historical_fast_metrics"),
        "dualdiff_mean": (payload.get("dualdiff") or {}).get("mean_metrics"),
        "dualdiff_top3": (payload.get("dualdiff") or {}).get("top3_metrics"),
    }))
    lines.append("")
    lines.append("## Time")
    lines.append("")
    time_stats = payload["time_stats"]
    lines.append(f"- sampler: `{time_stats.get('sampler_elapsed_hms')}`")
    lines.append(f"- finalize/eval: `{time_stats.get('finalize_elapsed_hms')}`")
    lines.append(f"- total: `{time_stats.get('total_elapsed_hms')}`")
    if payload.get("historical_fast_time_hms") is not None:
        lines.append(f"- historical sman9 fast total: `{payload['historical_fast_time_hms']}`")
    lines.append("")
    lines.append("## Tier-1 Diagnostics")
    lines.append("")
    lines.append(f"- seed_a: `{payload.get('boost_seed_info', {}).get('seed_a')}`")
    lines.append(f"- seed_b: `{payload.get('boost_seed_info', {}).get('seed_b')}`")
    lines.append(f"- seed pair tanimoto: `{payload.get('boost_seed_info', {}).get('seed_pair_tanimoto')}`")
    lines.append(f"- boost family count: `{payload.get('boost_seed_info', {}).get('boost_family_count')}`")
    lines.append(f"- union boost count: `{payload.get('boost_seed_info', {}).get('union_boost_count')}`")
    lines.append(f"- tier1 (1 dock_family_boost + 1 dock + 1 balanced) feasible trio count: `{payload.get('tier1_feasible_count')}`")
    lines.append(f"- second dock gap: `{payload.get('second_dock_gap')}`")
    lines.append(f"- balanced replacement count: `{payload.get('balanced_replacement_count')}`")
    for entry in payload.get("top5_tier1_trios", []):
        metrics = entry["metrics"]
        lines.append(
            f"- names `{entry['names']}` lanes `{entry['lanes']}` "
            f"dock `{fmt_num(metrics.get('combined_dock'))}` dual-high-aff `{fmt_num(metrics.get('dual_high_aff'))}` "
            f"QED `{fmt_num(metrics.get('qed'))}` SA `{fmt_num(metrics.get('sa'))}` diversity `{fmt_num(metrics.get('diversity'))}`"
        )
    lines.append("")
    lines.append("## Top Full-Dock Triads")
    lines.append("")
    for entry in payload.get("top5_full_dock_triads", []):
        metrics = entry["metrics"]
        lines.append(
            f"- names `{entry['names']}` lanes `{entry['lanes']}` "
            f"dock `{fmt_num(metrics.get('combined_dock'))}` dual-high-aff `{fmt_num(metrics.get('dual_high_aff'))}` "
            f"QED `{fmt_num(metrics.get('qed'))}` SA `{fmt_num(metrics.get('sa'))}` diversity `{fmt_num(metrics.get('diversity'))}`"
        )
    lines.append("")
    lines.append("## Top Boost-Containing Triads")
    lines.append("")
    for entry in payload.get("top5_boost_triads", []):
        metrics = entry["metrics"]
        lines.append(
            f"- names `{entry['names']}` lanes `{entry['lanes']}` "
            f"dock `{fmt_num(metrics.get('combined_dock'))}` dual-high-aff `{fmt_num(metrics.get('dual_high_aff'))}` "
            f"QED `{fmt_num(metrics.get('qed'))}` SA `{fmt_num(metrics.get('sa'))}` diversity `{fmt_num(metrics.get('diversity'))}`"
        )
    lines.append("")
    lines.append("## Pair Memory Hits")
    lines.append("")
    for item in payload.get("pair_memory_hits", []):
        lines.append(
            f"- run `{item.get('run_id')}` preset `{item.get('preset_name')}` "
            f"profile `{item.get('reference_profile')}` similarity `{fmt_num(item.get('similarity_score'))}` "
            f"dock `{fmt_num(item.get('final_combined_dock'))}` QED `{fmt_num(item.get('final_qed'))}` SA `{fmt_num(item.get('final_sa'))}`"
        )
    lines.append("")
    lines.append("## Lane Bias")
    lines.append("")
    for label, entries in (
        ("dock", payload.get("dock_lane_bias_summary", [])),
        ("balanced", payload.get("balanced_lane_bias_summary", [])),
    ):
        lines.append(f"- {label}: `{entries}`")
    lines.append("")
    lines.append("## Comparison")
    lines.append("")
    lines.append(f"- beats historical sman9 fast: `{payload.get('beats_historical_fast')}`")
    lines.append(f"- beats DualDiff mean: `{payload['beats_dualdiff_mean']}`")
    lines.append(f"- beats DualDiff top-3: `{payload['beats_dualdiff_top3']}`")
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n")


def historical_fast_summary(path: Path) -> Tuple[Optional[dict], Optional[str]]:
    payload = maybe_load_json(path)
    if payload is None:
        return None, None
    metrics = dict(payload.get("final_official_metrics") or {})
    if "max_pairwise_tanimoto" in metrics and base.finite_number(metrics.get("max_pairwise_tanimoto")):
        metrics["diversity"] = float(1.0 - float(metrics["max_pairwise_tanimoto"]))
    else:
        metrics["diversity"] = None
    metrics["dual_high_aff"] = None
    time_stats = payload.get("time_stats") or {}
    return metrics, time_stats.get("total_elapsed_hms")


def run_union_stage(args, pair: Tuple[int, int], union_candidates: Sequence[dict]):
    union_payload = {
        "mols": [item["mol"] for item in union_candidates],
        "smiles": [item["smiles"] for item in union_candidates],
        "candidate_names": [item["name"] for item in union_candidates],
        "candidate_origins": [item["origin"] for item in union_candidates],
        "candidate_records_summary": [candidate_summary(item) for item in union_candidates],
        "selection_stage": "sman9_dockfinal_union",
    }
    union_sample_pt = base.write_sample_pt(args.union_sample_root, pair, union_payload)
    union_score_self = args.union_score_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    union_score_target = args.union_score_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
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
    else:
        score_candidates = [proxy_score_candidate(item) for item in union_candidates]
    return union_sample_pt, union_score_self, union_score_target, score_candidates


def shortlist_and_full(args, pair: Tuple[int, int], score_candidates: Sequence[dict]):
    shortlist_candidates, shortlist_diagnostics = choose_shortlist(score_candidates, limit=SHORTLIST_CAP)
    shortlist_payload = {
        "mols": [item["mol"] for item in shortlist_candidates],
        "smiles": [item["smiles"] for item in shortlist_candidates],
        "candidate_names": [item["name"] for item in shortlist_candidates],
        "candidate_origins": [item["origin"] for item in shortlist_candidates],
        "selection_stage": "sman9_dockfinal_shortlist_full",
    }
    shortlist_sample_pt = base.write_sample_pt(args.shortlist_sample_root, pair, shortlist_payload)
    shortlist_full_self = args.shortlist_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
    shortlist_full_target = args.shortlist_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
    full_candidates: List[dict] = []
    full_self_by_union_index: Dict[int, dict] = {}
    full_target_by_union_index: Dict[int, dict] = {}
    if args.run_eval:
        env = base.os.environ.copy()
        env["PYTHONPATH"] = f"{SMAN_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

        base.run_eval_suite(args.synergy_idx, args.vina_seed, len(shortlist_candidates), env, args.shortlist_sample_root, args.shortlist_full_root, "vina_full")
        shortlist_full_rows = base.parse_eval_rows(base.load_pickle(shortlist_full_self), base.load_pickle(shortlist_full_target))
        full_candidates = [
            official_full_candidate(shortlist_candidates[int(row["sample_idx"])], row)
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
    return shortlist_sample_pt, shortlist_full_self, shortlist_full_target, shortlist_candidates, full_candidates, full_self_by_union_index, full_target_by_union_index, shortlist_diagnostics


def write_final_subset(
    args,
    pair: Tuple[int, int],
    selected_candidates: Sequence[dict],
    selected_union_indices: Sequence[int],
    union_score_self: Path,
    union_score_target: Path,
    full_self_by_union_index: Dict[int, dict],
    full_target_by_union_index: Dict[int, dict],
    selection_stage: str,
):
    final_sample_payload = {
        "mols": [item["mol"] for item in selected_candidates],
        "smiles": [item["smiles"] for item in selected_candidates],
        "candidate_names": [item["name"] for item in selected_candidates],
        "candidate_origins": [item["origin"] for item in selected_candidates],
        "selection_summary": {
            "synergy_idx": int(args.synergy_idx),
            "pair": [pair[0], pair[1]],
            "selected_union_indices": list(selected_union_indices),
            "selected_candidate_names": [item["name"] for item in selected_candidates],
            "selected_candidate_origins": [item["origin"] for item in selected_candidates],
        },
        "selection_stage": selection_stage,
    }
    final_sample_pt = base.write_sample_pt(args.final_sample_root, pair, final_sample_payload)
    final_official_metrics = None
    if args.run_eval:
        final_score_self = args.final_score_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
        final_score_target = args.final_score_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
        final_full_self = args.final_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
        final_full_target = args.final_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
        union_score_self_rows = base.load_pickle(union_score_self)
        union_score_target_rows = base.load_pickle(union_score_target)
        base.write_pickle(final_score_self, [union_score_self_rows[idx] for idx in selected_union_indices])
        base.write_pickle(final_score_target, [union_score_target_rows[idx] for idx in selected_union_indices])
        base.write_pickle(final_full_self, [full_self_by_union_index[idx] for idx in selected_union_indices if idx in full_self_by_union_index])
        base.write_pickle(final_full_target, [full_target_by_union_index[idx] for idx in selected_union_indices if idx in full_target_by_union_index])
        final_official_metrics = summarize_paper_metrics(selected_candidates)
    args.pointer_path.parent.mkdir(parents=True, exist_ok=True)
    args.pointer_path.write_text(str(final_sample_pt.resolve()) + "\n")
    return final_sample_pt, final_official_metrics


def main() -> None:
    args = build_parser().parse_args()
    run_plan = maybe_load_json(args.run_plan_json) if args.run_plan_json is not None else None
    pair = (int(args.pair_idx1), int(args.pair_idx2))
    final_sample_pt = None
    report = None
    code_snapshot = None
    try:
        expected_pair = load_expected_pair(int(args.synergy_idx))
        if expected_pair is not None and pair != expected_pair:
            raise RuntimeError(f"pair {pair} does not match expected pair {expected_pair} for synergy_idx={args.synergy_idx}")

        sample = torch.load(args.frontier_sample_pt, weights_only=False)
        base.require_keys(sample, args.frontier_sample_pt, ("v10_1d_parent_records", "v10_1d_frontier_records", "v10_1d_lane_summary"))

        union_candidates, boost_seed_info = build_union_candidates_with_refine(sample, pair, cap=UNION_CAP)
        if len(union_candidates) < 3:
            raise RuntimeError(f"need at least 3 union candidates, found {len(union_candidates)}")

        union_sample_pt, union_score_self, union_score_target, score_candidates = run_union_stage(args, pair, union_candidates)
        maybe_record_registry_event(
            args,
            "union_stage_complete",
            {
                "union_pool": len(union_candidates),
                "score_pool": len(score_candidates),
                "union_lane_counts": summarize_lane_counts(union_candidates),
            },
        )
        shortlist_sample_pt, shortlist_full_self, shortlist_full_target, shortlist_candidates, full_candidates, full_self_by_union_index, full_target_by_union_index, shortlist_diagnostics = shortlist_and_full(args, pair, score_candidates)
        maybe_record_registry_event(
            args,
            "shortlist_stage_complete",
            {
                "shortlist_pool": len(shortlist_candidates),
                "full_pool": len(full_candidates),
                "shortlist_composition": shortlist_composition(shortlist_candidates),
                "shortlist_constraints": dict(shortlist_diagnostics.get("shortlist_constraints", {})),
            },
        )

        if args.selection_track == "diagnostic" and not args.run_eval:
            full_candidates = supplement_diagnostic_candidates(full_candidates, score_candidates)

        rescue_candidates: List[dict] = []
        rescue_triggered = False
        selected_reason = "shortlist_only"

        if args.selection_track == "faithful" and args.validation_mode == "formal" and not shortlist_has_valid_trio(full_candidates, selection_track=args.selection_track):
            shortlisted_ids = {int(item["union_index"]) for item in shortlist_candidates}
            rescue_candidates = choose_rescue_candidates(score_candidates, shortlisted_ids, full_candidates, limit=RESCUE_CAP)
            if rescue_candidates:
                rescue_triggered = True
                rescue_payload = {
                    "mols": [item["mol"] for item in rescue_candidates],
                    "smiles": [item["smiles"] for item in rescue_candidates],
                    "candidate_names": [item["name"] for item in rescue_candidates],
                    "candidate_origins": [item["origin"] for item in rescue_candidates],
                    "selection_stage": "sman9_dockfinal_rescue_full",
                }
                base.write_sample_pt(args.rescue_sample_root, pair, rescue_payload)
                if args.run_eval:
                    env = base.os.environ.copy()
                    env["PYTHONPATH"] = f"{SMAN_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

                    base.run_eval_suite(args.synergy_idx, args.vina_seed, len(rescue_candidates), env, args.rescue_sample_root, args.rescue_full_root, "vina_full")
                    rescue_full_self = args.rescue_full_root / str(pair[0]) / str(pair[1]) / "eval_all_self.pkl"
                    rescue_full_target = args.rescue_full_root / str(pair[0]) / str(pair[1]) / "eval_all.pkl"
                    rescue_rows = base.parse_eval_rows(base.load_pickle(rescue_full_self), base.load_pickle(rescue_full_target))
                    rescue_full_candidates = [
                        official_full_candidate(rescue_candidates[int(row["sample_idx"])], row)
                        for row in rescue_rows
                        if int(row["sample_idx"]) < len(rescue_candidates)
                    ]
                    full_candidates.extend(rescue_full_candidates)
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
                selected_reason = "shortlist_plus_rescue"
                maybe_record_registry_event(
                    args,
                    "rescue_stage_complete",
                    {
                        "rescue_pool": len(rescue_candidates),
                        "full_pool_after_rescue": len(full_candidates),
                    },
                )

        selected_candidates, trio_reason = choose_best_trio(full_candidates, selection_track=args.selection_track)
        if args.selection_track == "diagnostic":
            selected_reason = trio_reason
        elif args.validation_mode == "quick":
            selected_reason = f"quick_{trio_reason}"
        elif not rescue_triggered:
            selected_reason = trio_reason
        selected_union_indices = [int(item["union_index"]) for item in selected_candidates]
        selected_metrics = summarize_paper_metrics(selected_candidates)

        if args.selection_track == "diagnostic":
            selection_stage = "sman9_dockfinal_diagnostic_quick_trio" if args.validation_mode == "quick" else "sman9_dockfinal_diagnostic_final_trio"
        else:
            selection_stage = "sman9_dockfinal_quick_trio" if args.validation_mode == "quick" else "sman9_dockfinal_final_trio"
        final_sample_pt, final_official_metrics = write_final_subset(
            args,
            pair,
            selected_candidates,
            selected_union_indices,
            union_score_self,
            union_score_target,
            full_self_by_union_index,
            full_target_by_union_index,
            selection_stage,
        )

        time_stats = fast.compute_time_stats(args, args.frontier_sample_pt)
        dualdiff = None
        historical_fast_metrics, historical_fast_time_hms = historical_fast_summary(args.historical_fast_report_json)
        top5_tier1 = tier1_ranked_trios(full_candidates, limit=5)
        top5_boost = top_boost_triads(full_candidates, limit=5)
        code_snapshot = git_snapshot()

        report = {
            "run_id": args.run_id,
            "run_registry_path": str(args.run_registry_path.resolve()),
            "run_plan_json": str(args.run_plan_json.resolve()) if args.run_plan_json is not None else None,
            "synergy_idx": int(args.synergy_idx),
            "pair": [pair[0], pair[1]],
            "validation_mode": args.validation_mode,
            "selection_track": args.selection_track,
            "run_eval": bool(args.run_eval),
            "code_snapshot": code_snapshot,
            "archive_mode": args.archive_mode or str(sample.get("fix4_parent_mode", "")),
            "difficulty_class": args.difficulty_class,
            "effective_difficulty_class": run_plan.get("effective_difficulty_class", args.difficulty_class) if run_plan is not None else args.difficulty_class,
            "policy_profile": args.policy_profile,
            "feature_source": run_plan.get("feature_source") if run_plan is not None else sample.get("feature_source"),
            "intrinsic_profile": run_plan.get("intrinsic_profile") if run_plan is not None else sample.get("intrinsic_profile"),
            "intrinsic_features": dict(run_plan.get("intrinsic_features", {})) if run_plan is not None and run_plan.get("intrinsic_features") else dict(sample.get("intrinsic_features", {})) if sample.get("intrinsic_features") else None,
            "reference_profile": args.reference_profile,
            "preset_name": args.preset_name,
            "difficulty_score": run_plan.get("difficulty_score") if run_plan is not None else None,
            "difficulty_reasons": list(run_plan.get("difficulty_reasons", [])) if run_plan is not None else [],
            "pair_memory_topk": run_plan.get("pair_memory_topk") if run_plan is not None else None,
            "pair_memory_min_score": run_plan.get("pair_memory_min_score") if run_plan is not None else None,
            "pair_memory_hits": list(run_plan.get("pair_memory_hits", [])) if run_plan is not None else list(sample.get("pair_memory_hits", [])),
            "pair_memory_hit_count": int(run_plan.get("pair_memory_hit_count", 0)) if run_plan is not None else int(sample.get("pair_memory_hit_count", 0)),
            "pair_memory_upgrade_applied": bool(run_plan.get("pair_memory_upgrade_applied", False)) if run_plan is not None else False,
            "preset_source": run_plan.get("preset_source") if run_plan is not None else None,
            "preset_decision_trace": dict(run_plan.get("preset_decision_trace", {})) if run_plan is not None else dict(sample.get("preset_decision_trace", {})),
            "preset_values": dict(run_plan.get("preset_values", {})) if run_plan is not None else {},
            "reference_stats": dict(run_plan.get("reference_stats", {})) if run_plan is not None and run_plan.get("reference_stats") else None,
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
            "selection_stage": selection_stage,
            "selected_union_indices": selected_union_indices,
            "selected_candidate_summary": [candidate_summary(item) for item in selected_candidates],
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
            "union_lane_counts": summarize_lane_counts(union_candidates),
            "shortlist_composition": shortlist_composition(shortlist_candidates),
            "shortlist_constraints": dict(shortlist_diagnostics.get("shortlist_constraints", {})),
            "full_pool_composition": summarize_lane_counts(full_candidates),
            "boost_seed_info": boost_seed_info,
            "dock_lane_bias_summary": list(sample.get("dock_lane_bias_summary", [])),
            "balanced_lane_bias_summary": list(sample.get("balanced_lane_bias_summary", [])),
            "balanced_replacement_count": int(shortlist_diagnostics.get("balanced_replacement_count", 0)),
            "second_dock_gap": second_dock_gap(selected_candidates),
            "final_lane_counts": summarize_lane_counts(selected_candidates),
            "tier1_feasible_count": len(tier1_ranked_trios(full_candidates, limit=10_000)),
            "top5_tier1_trios": top5_tier1,
            "top5_full_dock_triads": top_full_dock_triads(full_candidates, limit=5),
            "top5_boost_triads": top5_boost,
            "rescue_triggered": bool(rescue_triggered),
            "dualdiff": dualdiff,
            "historical_fast_metrics": historical_fast_metrics,
            "historical_fast_time_hms": historical_fast_time_hms,
            "time_stats": time_stats,
        }
        report["beats_historical_fast"] = compare_to_historical(report["final_official_metrics"], historical_fast_metrics)
        report["beats_dualdiff_mean"] = compare_paper_metrics(
            report["final_official_metrics"],
            dualdiff["mean_metrics"] if isinstance(dualdiff, dict) else None,
        )
        report["beats_dualdiff_top3"] = compare_paper_metrics(
            report["final_official_metrics"],
            dualdiff.get("top3_metrics") if isinstance(dualdiff, dict) else None,
        )
        render_report(args, report)
        maybe_record_registry_event(
            args,
            "selection_complete",
            {
                "selected_reason": selected_reason,
                "selected_union_indices": selected_union_indices,
                "final_metrics": report["final_official_metrics"],
            },
        )
        if args.run_id:
            runtime.register_run_finish(
                args.run_registry_path,
                args.run_id,
                status="completed",
                report_json_path=args.report_json,
                final_sample_pt=final_sample_pt,
                frontier_sample_pt=args.frontier_sample_pt,
                code_snapshot=code_snapshot,
                final_metrics=report["final_official_metrics"],
                time_stats=time_stats,
                notes={
                    "selected_reason": selected_reason,
                    "difficulty_class": report["effective_difficulty_class"],
                    "policy_profile": args.policy_profile,
                },
                report_payload=report,
            )
    except Exception as exc:
        if args.run_id:
            runtime.register_run_finish(
                args.run_registry_path,
                args.run_id,
                status="failed",
                report_json_path=args.report_json if args.report_json.exists() else None,
                final_sample_pt=final_sample_pt,
                frontier_sample_pt=args.frontier_sample_pt if args.frontier_sample_pt.exists() else None,
                code_snapshot=code_snapshot or git_snapshot(),
                final_metrics=report.get("final_official_metrics") if isinstance(report, dict) else None,
                time_stats=report.get("time_stats") if isinstance(report, dict) else None,
                notes={"error": str(exc)},
                report_payload=report if isinstance(report, dict) else None,
            )
        raise


if __name__ == "__main__":
    main()
