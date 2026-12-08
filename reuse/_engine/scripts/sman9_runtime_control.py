#!/usr/bin/env python
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import shlex
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

import sman9_memory_bias as memory_bias
from utils.project_paths import case_inputs


SCRIPT_PATH = Path(__file__).resolve()
SMAN_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SMAN_ROOT.parent

PRESET_FIELDS = [
    "GEN_SAMPLES",
    "ARCHIVE_SIZE",
    "CAND_MULT",
    "LATENT_SEARCH_POPULATION",
    "LATENT_SEARCH_GENERATIONS",
    "LATENT_SEARCH_EVAL_SAMPLES",
    "V9_ARCHIVE_TOPK",
    "V10_1D_PARENT_TOPK",
    "V10_1D_PARENT_CANDIDATE_SCAN",
    "V10_1D_DOCK_RULE_EDITS_PER_PARENT",
    "V10_1D_CHEM_RULE_EDITS_PER_PARENT",
    "V10_1D_BALANCED_RULE_EDITS_PER_PARENT",
    "V10_1D_RESTART_RESAMPLES",
    "V10_1D_RESTART_CANDIDATE_SCAN",
    "V10_1D_FRONTIER_SIZE",
    "V10_1D_FRONTIER_DOCK_QUOTA",
    "V10_1D_FRONTIER_CHEM_QUOTA",
    "V10_1D_FRONTIER_BALANCED_QUOTA",
    "V10_1D_FRONTIER_RESTART_QUOTA",
    "V10_TANIMOTO_MIN",
    "V10_TANIMOTO_MAX",
]

PRESETS: Dict[str, Dict[str, object]] = {
    "easy": {
        "preset_name": "easy_fast_v1",
        "policy_profile": "easy_fast_v1",
        "preset_values": {
            "GEN_SAMPLES": 6,
            "ARCHIVE_SIZE": 12,
            "CAND_MULT": 4,
            "LATENT_SEARCH_POPULATION": 3,
            "LATENT_SEARCH_GENERATIONS": 2,
            "LATENT_SEARCH_EVAL_SAMPLES": 1,
            "V9_ARCHIVE_TOPK": 3,
            "V10_1D_PARENT_TOPK": 6,
            "V10_1D_PARENT_CANDIDATE_SCAN": 20,
            "V10_1D_DOCK_RULE_EDITS_PER_PARENT": 3,
            "V10_1D_CHEM_RULE_EDITS_PER_PARENT": 0,
            "V10_1D_BALANCED_RULE_EDITS_PER_PARENT": 3,
            "V10_1D_RESTART_RESAMPLES": 0,
            "V10_1D_RESTART_CANDIDATE_SCAN": 0,
            "V10_1D_FRONTIER_SIZE": 14,
            "V10_1D_FRONTIER_DOCK_QUOTA": 5,
            "V10_1D_FRONTIER_CHEM_QUOTA": 0,
            "V10_1D_FRONTIER_BALANCED_QUOTA": 5,
            "V10_1D_FRONTIER_RESTART_QUOTA": 0,
            "V10_TANIMOTO_MIN": 0.45,
            "V10_TANIMOTO_MAX": 0.92,
        },
    },
    "medium": {
        "preset_name": "medium_adaptive_v1",
        "policy_profile": "medium_adaptive_v1",
        "preset_values": {
            "GEN_SAMPLES": 6,
            "ARCHIVE_SIZE": 14,
            "CAND_MULT": 5,
            "LATENT_SEARCH_POPULATION": 4,
            "LATENT_SEARCH_GENERATIONS": 2,
            "LATENT_SEARCH_EVAL_SAMPLES": 1,
            "V9_ARCHIVE_TOPK": 3,
            "V10_1D_PARENT_TOPK": 6,
            "V10_1D_PARENT_CANDIDATE_SCAN": 24,
            "V10_1D_DOCK_RULE_EDITS_PER_PARENT": 3,
            "V10_1D_CHEM_RULE_EDITS_PER_PARENT": 1,
            "V10_1D_BALANCED_RULE_EDITS_PER_PARENT": 4,
            "V10_1D_RESTART_RESAMPLES": 1,
            "V10_1D_RESTART_CANDIDATE_SCAN": 12,
            "V10_1D_FRONTIER_SIZE": 15,
            "V10_1D_FRONTIER_DOCK_QUOTA": 6,
            "V10_1D_FRONTIER_CHEM_QUOTA": 1,
            "V10_1D_FRONTIER_BALANCED_QUOTA": 5,
            "V10_1D_FRONTIER_RESTART_QUOTA": 1,
            "V10_TANIMOTO_MIN": 0.43,
            "V10_TANIMOTO_MAX": 0.92,
        },
    },
    "hard": {
        "preset_name": "hard_fix4dock_v1",
        "policy_profile": "hard_fix4dock_v1",
        "preset_values": {
            "GEN_SAMPLES": 8,
            "ARCHIVE_SIZE": 16,
            "CAND_MULT": 6,
            "LATENT_SEARCH_POPULATION": 4,
            "LATENT_SEARCH_GENERATIONS": 3,
            "LATENT_SEARCH_EVAL_SAMPLES": 2,
            "V9_ARCHIVE_TOPK": 3,
            "V10_1D_PARENT_TOPK": 6,
            "V10_1D_PARENT_CANDIDATE_SCAN": 32,
            "V10_1D_DOCK_RULE_EDITS_PER_PARENT": 3,
            "V10_1D_CHEM_RULE_EDITS_PER_PARENT": 1,
            "V10_1D_BALANCED_RULE_EDITS_PER_PARENT": 4,
            "V10_1D_RESTART_RESAMPLES": 1,
            "V10_1D_RESTART_CANDIDATE_SCAN": 12,
            "V10_1D_FRONTIER_SIZE": 16,
            "V10_1D_FRONTIER_DOCK_QUOTA": 6,
            "V10_1D_FRONTIER_CHEM_QUOTA": 1,
            "V10_1D_FRONTIER_BALANCED_QUOTA": 6,
            "V10_1D_FRONTIER_RESTART_QUOTA": 1,
            "V10_TANIMOTO_MIN": 0.42,
            "V10_TANIMOTO_MAX": 0.92,
        },
    },
}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def str2bool(value: object) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def _percentile_or_none(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def load_sdf_reference_stats(sdf_dir: Path) -> Optional[dict]:
    sdf_paths = sorted(glob.glob(str(sdf_dir / "*.sdf")))
    if not sdf_paths:
        return None

    atom_counts: List[int] = []
    heavy_atoms: List[int] = []
    mol_weights: List[float] = []
    tpsa_values: List[float] = []
    largest_rings: List[int] = []
    logp_values: List[float] = []
    hetero_ratios: List[float] = []
    element_counter: Dict[str, int] = {}

    for sdf_path in sdf_paths:
        mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
        atom_counts.append(int(mol.GetNumAtoms()))
        heavy_atoms.append(int(mol.GetNumHeavyAtoms()))
        mol_weights.append(float(Descriptors.ExactMolWt(mol)))
        tpsa_values.append(float(rdMolDescriptors.CalcTPSA(mol)))
        logp_values.append(float(Descriptors.MolLogP(mol)))
        largest_rings.append(int(max(ring_sizes) if ring_sizes else 0))
        atoms = list(mol.GetAtoms())
        hetero_atoms = sum(1 for atom in atoms if atom.GetAtomicNum() not in (1, 6))
        hetero_ratios.append(float(hetero_atoms / max(len(atoms), 1)))
        for atom in atoms:
            symbol = atom.GetSymbol()
            element_counter[symbol] = element_counter.get(symbol, 0) + 1

    if not atom_counts:
        return None

    atom_counts_sorted = sorted(atom_counts)
    heavy_atoms_sorted = sorted(heavy_atoms)
    mid_idx = len(atom_counts_sorted) // 2
    total_atoms = max(sum(element_counter.values()), 1)
    return {
        "count": int(len(atom_counts_sorted)),
        "atom_mean": float(np.mean(atom_counts_sorted)),
        "atom_median": int(atom_counts_sorted[mid_idx]),
        "atom_p25": int(round(_percentile_or_none(atom_counts_sorted, 25) or atom_counts_sorted[mid_idx])),
        "atom_p75": int(round(_percentile_or_none(atom_counts_sorted, 75) or atom_counts_sorted[mid_idx])),
        "heavy_mean": float(np.mean(heavy_atoms_sorted)),
        "heavy_median": int(heavy_atoms_sorted[len(heavy_atoms_sorted) // 2]),
        "mw_mean": float(np.mean(mol_weights)),
        "mw_p25": float(_percentile_or_none(mol_weights, 25) or np.mean(mol_weights)),
        "mw_p75": float(_percentile_or_none(mol_weights, 75) or np.mean(mol_weights)),
        "tpsa_mean": float(np.mean(tpsa_values)),
        "tpsa_p25": float(_percentile_or_none(tpsa_values, 25) or np.mean(tpsa_values)),
        "tpsa_p75": float(_percentile_or_none(tpsa_values, 75) or np.mean(tpsa_values)),
        "largest_ring_mean": float(np.mean(largest_rings)),
        "largest_ring_p25": float(_percentile_or_none(largest_rings, 25) or np.mean(largest_rings)),
        "largest_ring_p75": float(_percentile_or_none(largest_rings, 75) or np.mean(largest_rings)),
        "logp_mean": float(np.mean(logp_values)),
        "logp_p25": float(_percentile_or_none(logp_values, 25) or np.mean(logp_values)),
        "logp_p75": float(_percentile_or_none(logp_values, 75) or np.mean(logp_values)),
        "hetero_ratio_p25": float(_percentile_or_none(hetero_ratios, 25) or np.mean(hetero_ratios)),
        "hetero_ratio_mean": float(np.mean(hetero_ratios)),
        "hetero_ratio_p75": float(_percentile_or_none(hetero_ratios, 75) or np.mean(hetero_ratios)),
        "carbon_ratio": float(element_counter.get("C", 0) / total_atoms),
        "nitrogen_ratio": float(element_counter.get("N", 0) / total_atoms),
        "oxygen_ratio": float(element_counter.get("O", 0) / total_atoms),
        "sulfur_ratio": float(element_counter.get("S", 0) / total_atoms),
        "source_dir": str(sdf_dir.resolve()),
    }


def _load_anchor_intrinsic_summary(sdf_path: Path) -> Optional[dict]:
    if not sdf_path.exists():
        return None
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    atoms = list(mol.GetAtoms())
    ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    hetero_atoms = sum(1 for atom in atoms if atom.GetAtomicNum() not in (1, 6))
    return {
        "anchor_atom_count": int(mol.GetNumAtoms()),
        "anchor_heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "anchor_mw": float(Descriptors.ExactMolWt(mol)),
        "anchor_tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "anchor_logp": float(Descriptors.MolLogP(mol)),
        "anchor_largest_ring": int(max(ring_sizes) if ring_sizes else 0),
        "anchor_hetero_ratio": float(hetero_atoms / max(len(atoms), 1)),
    }


def _count_pdb_atoms(pdb_path: Path) -> int:
    if not pdb_path.exists():
        return 0
    count = 0
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")):
                count += 1
    return int(count)


def get_intrinsic_asset_dirs(pair_idx1: int, pair_idx2: int) -> List[Path]:
    return [Path(case_inputs())]


def infer_pair_intrinsic_features(pair_idx1: int, pair_idx2: int) -> Optional[dict]:
    for asset_dir in get_intrinsic_asset_dirs(pair_idx1, pair_idx2):
        anchor_1 = _load_anchor_intrinsic_summary(asset_dir / "anchor_mol_1.sdf")
        anchor_2 = _load_anchor_intrinsic_summary(asset_dir / "anchor_mol_2.sdf")
        if anchor_1 is None or anchor_2 is None:
            continue
        anchors = [anchor_1, anchor_2]
        atom_values = [item["anchor_atom_count"] for item in anchors]
        heavy_values = [item["anchor_heavy_atom_count"] for item in anchors]
        mw_values = [item["anchor_mw"] for item in anchors]
        tpsa_values = [item["anchor_tpsa"] for item in anchors]
        logp_values = [item["anchor_logp"] for item in anchors]
        ring_values = [item["anchor_largest_ring"] for item in anchors]
        hetero_values = [item["anchor_hetero_ratio"] for item in anchors]
        pocket_atom_count_1 = _count_pdb_atoms(asset_dir / "pocket_10A_1_transformed.pdb")
        pocket_atom_count_2 = _count_pdb_atoms(asset_dir / "pocket_10A_2.pdb")
        atom_max = int(max(atom_values))
        atom_min = int(min(atom_values))
        ring_max = int(max(ring_values))
        tpsa_max = float(max(tpsa_values))
        tpsa_min = float(min(tpsa_values))
        mw_max = float(max(mw_values))
        logp_max = float(max(logp_values))
        hetero_ratio_max = float(max(hetero_values))
        hetero_ratio_min = float(min(hetero_values))
        return {
            "count": 2,
            "feature_source": "pair_intrinsic_assets",
            "source_dir": str(asset_dir.resolve()),
            "anchor_summaries": [
                dict(anchor_1, anchor_name="anchor_mol_1.sdf"),
                dict(anchor_2, anchor_name="anchor_mol_2.sdf"),
            ],
            "anchor_atom_count": atom_max,
            "anchor_heavy_atom_count": int(max(heavy_values)),
            "anchor_mw": mw_max,
            "anchor_tpsa": tpsa_max,
            "anchor_logp": logp_max,
            "anchor_largest_ring": ring_max,
            "anchor_hetero_ratio": hetero_ratio_max,
            "atom_mean": float(np.mean(atom_values)),
            "atom_median": atom_max,
            "atom_p25": atom_min,
            "atom_p75": atom_max,
            "heavy_mean": float(np.mean(heavy_values)),
            "heavy_median": int(max(heavy_values)),
            "mw_mean": float(np.mean(mw_values)),
            "mw_p25": float(min(mw_values)),
            "mw_p75": mw_max,
            "tpsa_mean": float(np.mean(tpsa_values)),
            "tpsa_p25": tpsa_min,
            "tpsa_p75": tpsa_max,
            "largest_ring_mean": float(np.mean(ring_values)),
            "largest_ring_p25": float(min(ring_values)),
            "largest_ring_p75": float(ring_max),
            "logp_mean": float(np.mean(logp_values)),
            "logp_p25": float(min(logp_values)),
            "logp_p75": logp_max,
            "hetero_ratio_p25": hetero_ratio_min,
            "hetero_ratio_mean": hetero_ratio_max,
            "hetero_ratio_p75": hetero_ratio_max,
            "atom_max": atom_max,
            "atom_mean_pair": float(np.mean(atom_values)),
            "mw_max": mw_max,
            "tpsa_max": tpsa_max,
            "tpsa_min": tpsa_min,
            "logp_max": logp_max,
            "ring_max": ring_max,
            "hetero_ratio_min": hetero_ratio_min,
            "hetero_ratio_max": hetero_ratio_max,
            "pocket_atom_count_1": pocket_atom_count_1,
            "pocket_atom_count_2": pocket_atom_count_2,
            "pocket_atom_max": int(max(pocket_atom_count_1, pocket_atom_count_2)),
            "pocket_atom_min": int(min(pocket_atom_count_1, pocket_atom_count_2)),
            "pocket_atom_gap": int(abs(pocket_atom_count_1 - pocket_atom_count_2)),
        }
    return None


def infer_reference_stats(pair_idx1: int, pair_idx2: int) -> Optional[dict]:
    return infer_pair_intrinsic_features(pair_idx1, pair_idx2)


def infer_reference_profile(reference_stats: Optional[dict]) -> str:
    if reference_stats is None:
        return "mix"
    hetero_ratio = float(reference_stats.get("hetero_ratio_max", reference_stats.get("hetero_ratio_mean", 0.0)))
    tpsa_p75 = float(reference_stats.get("tpsa_max", reference_stats.get("tpsa_p75", 0.0)))
    logp_p75 = float(reference_stats.get("logp_max", reference_stats.get("logp_p75", 0.0)))
    low_polarity = tpsa_p75 < 85.0
    low_hetero = hetero_ratio < 0.18
    very_low_hetero = hetero_ratio < 0.14
    hydrophobic = logp_p75 > 6.0
    polar_heavy = tpsa_p75 > 135.0 and hetero_ratio > 0.26
    if polar_heavy:
        return "polar_mix"
    if low_polarity and very_low_hetero and hydrophobic:
        return "hydro_midmix"
    if low_polarity and low_hetero:
        return "lowmix"
    return "mix"


def classify_difficulty(archive_mode: str, reference_profile: str, reference_stats: Optional[dict]) -> Dict[str, object]:
    reasons: List[str] = []
    stats = reference_stats or {}
    mw_max = float(stats.get("mw_max", stats.get("mw_p75", 0.0)))
    tpsa_max = float(stats.get("tpsa_max", stats.get("tpsa_p75", 0.0)))
    tpsa_min = float(stats.get("tpsa_min", stats.get("tpsa_p25", 0.0)))
    ring_max = float(stats.get("ring_max", stats.get("largest_ring_p75", 0.0)))
    logp_max = float(stats.get("logp_max", stats.get("logp_p75", 0.0)))
    hetero_ratio_max = float(stats.get("hetero_ratio_max", stats.get("hetero_ratio_mean", 0.0)))
    pocket_atom_max = float(stats.get("pocket_atom_max", 0.0))
    pocket_atom_gap = float(stats.get("pocket_atom_gap", 0.0))

    hard_checks = [
        (mw_max >= 460.0, "mw_max_ge_460"),
        (ring_max >= 8.0, "ring_max_ge_8"),
        (tpsa_max >= 135.0, "tpsa_max_ge_135"),
        (tpsa_min <= 75.0 and logp_max >= 4.5, "low_tpsa_high_logp"),
        (hetero_ratio_max >= 0.33, "hetero_ratio_max_ge_0.33"),
        (pocket_atom_max >= 450.0 and pocket_atom_gap >= 180.0, "large_asymmetric_pocket"),
    ]
    easy_checks = [
        (mw_max < 390.0, "mw_max_lt_390"),
        (80.0 <= tpsa_max <= 130.0, "tpsa_max_between_80_130"),
        (ring_max <= 6.0, "ring_max_le_6"),
        (0.16 <= hetero_ratio_max <= 0.30, "hetero_ratio_max_between_0.16_0.30"),
        (pocket_atom_max < 380.0, "pocket_atom_max_lt_380"),
    ]

    hard_reasons = [reason for passed, reason in hard_checks if passed]
    easy_passes = [reason for passed, reason in easy_checks if passed]

    if hard_reasons:
        difficulty_class = "hard"
        reasons.extend(hard_reasons)
    elif len(easy_passes) == len(easy_checks):
        difficulty_class = "easy"
        reasons.extend(easy_passes)
    else:
        difficulty_class = "medium"
        reasons.extend(easy_passes)
        reasons.append(f"profile:{reference_profile}")

    score = int(len(hard_reasons) if hard_reasons else len(easy_passes))

    return {
        "difficulty_class": difficulty_class,
        "difficulty_score": int(score),
        "reasons": reasons,
    }


def target_atom_count_from_reference_stats(reference_stats: Optional[dict]) -> int:
    stats = reference_stats or {}
    return int(stats.get("anchor_atom_count", stats.get("atom_median", stats.get("atom_max", 0))) or 0)


def atom_bin_from_reference_stats(reference_stats: Optional[dict]) -> int:
    return int(max(0, target_atom_count_from_reference_stats(reference_stats)) // 4)


def tpsa_bucket_from_reference_stats(reference_stats: Optional[dict]) -> int:
    stats = reference_stats or {}
    return int(max(0.0, float(stats.get("tpsa_max", stats.get("tpsa_p75", 0.0)))) // 20.0)


def ring_bucket_from_reference_stats(reference_stats: Optional[dict]) -> int:
    stats = reference_stats or {}
    return int(max(0.0, float(stats.get("ring_max", stats.get("largest_ring_p75", 0.0)))) // 1.0)


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(out):
        return float(default)
    return float(out)


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def maybe_load_json(path: Optional[Path]) -> Optional[dict]:
    if path is None or not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def extract_pair_memory_row(run_row: dict, report_payload: dict) -> Optional[dict]:
    final_metrics = dict(report_payload.get("final_official_metrics") or {})
    if not all(key in final_metrics for key in ("combined_dock", "qed", "sa")):
        return None
    if str(run_row.get("status", "")) != "completed":
        return None
    if str(run_row.get("validation_mode", "")) != "formal":
        return None
    if not bool(int(run_row.get("run_eval", 0) or 0)):
        return None
    reference_stats = dict(report_payload.get("reference_stats") or {})
    selected_summary = list(report_payload.get("selected_candidate_summary") or [])
    selected_dock_ops = sorted(
        {
            str(item.get("edit_operation", ""))
            for item in selected_summary
            if str(item.get("source_lane", "")) in {"dock_edit_lane", "dock_family_boost_lane"} and str(item.get("edit_operation", ""))
        }
    )
    selected_balanced_ops = sorted(
        {
            str(item.get("edit_operation", ""))
            for item in selected_summary
            if str(item.get("source_lane", "")) == "balanced_edit_lane" and str(item.get("edit_operation", ""))
        }
    )
    final_lane_counts = dict(report_payload.get("final_lane_counts") or {})
    return {
        "run_id": str(run_row["run_id"]),
        "synergy_idx": _safe_int(run_row.get("synergy_idx"), -1),
        "pair_idx1": _safe_int(run_row.get("pair_idx1"), -1),
        "pair_idx2": _safe_int(run_row.get("pair_idx2"), -1),
        "archive_mode": str(report_payload.get("archive_mode") or run_row.get("archive_mode", "")),
        "difficulty_class": str(report_payload.get("difficulty_class") or run_row.get("difficulty_class", "")),
        "preset_name": str(report_payload.get("preset_name") or run_row.get("preset_name", "")),
        "policy_profile": str(report_payload.get("policy_profile") or run_row.get("policy_profile", "")),
        "reference_profile": str(report_payload.get("reference_profile") or run_row.get("reference_profile", "")),
        "atom_bin": atom_bin_from_reference_stats(reference_stats),
        "tpsa_bucket": tpsa_bucket_from_reference_stats(reference_stats),
        "ring_bucket": ring_bucket_from_reference_stats(reference_stats),
        "final_combined_dock": _safe_float(final_metrics.get("combined_dock")),
        "final_qed": _safe_float(final_metrics.get("qed")),
        "final_sa": _safe_float(final_metrics.get("sa")),
        "dual_high_aff": _safe_float(final_metrics.get("dual_high_aff")),
        "diversity": _safe_float(final_metrics.get("diversity")),
        "frontier_dock_count": _safe_int(dict(report_payload.get("frontier_lane_counts") or {}).get("dock_edit_lane"), 0),
        "frontier_balanced_count": _safe_int(dict(report_payload.get("frontier_lane_counts") or {}).get("balanced_edit_lane"), 0),
        "selected_reason": str(report_payload.get("selected_reason", "")),
        "report_json_path": str(run_row.get("report_json_path") or report_payload.get("report_json_path") or ""),
        "selected_dock_ops_json": json.dumps(selected_dock_ops, ensure_ascii=True, sort_keys=True),
        "selected_balanced_ops_json": json.dumps(selected_balanced_ops, ensure_ascii=True, sort_keys=True),
        "selected_lane_counts_json": json.dumps(final_lane_counts, ensure_ascii=True, sort_keys=True),
    }


def upsert_pair_memory(path: Path, payload: dict) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO pair_memory (
                run_id, synergy_idx, pair_idx1, pair_idx2,
                archive_mode, difficulty_class, preset_name, policy_profile, reference_profile,
                atom_bin, tpsa_bucket, ring_bucket,
                final_combined_dock, final_qed, final_sa, dual_high_aff, diversity,
                frontier_dock_count, frontier_balanced_count, selected_reason, report_json_path,
                selected_dock_ops_json, selected_balanced_ops_json, selected_lane_counts_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                synergy_idx=excluded.synergy_idx,
                pair_idx1=excluded.pair_idx1,
                pair_idx2=excluded.pair_idx2,
                archive_mode=excluded.archive_mode,
                difficulty_class=excluded.difficulty_class,
                preset_name=excluded.preset_name,
                policy_profile=excluded.policy_profile,
                reference_profile=excluded.reference_profile,
                atom_bin=excluded.atom_bin,
                tpsa_bucket=excluded.tpsa_bucket,
                ring_bucket=excluded.ring_bucket,
                final_combined_dock=excluded.final_combined_dock,
                final_qed=excluded.final_qed,
                final_sa=excluded.final_sa,
                dual_high_aff=excluded.dual_high_aff,
                diversity=excluded.diversity,
                frontier_dock_count=excluded.frontier_dock_count,
                frontier_balanced_count=excluded.frontier_balanced_count,
                selected_reason=excluded.selected_reason,
                report_json_path=excluded.report_json_path,
                selected_dock_ops_json=excluded.selected_dock_ops_json,
                selected_balanced_ops_json=excluded.selected_balanced_ops_json,
                selected_lane_counts_json=excluded.selected_lane_counts_json
            """,
            (
                payload["run_id"],
                payload["synergy_idx"],
                payload["pair_idx1"],
                payload["pair_idx2"],
                payload["archive_mode"],
                payload["difficulty_class"],
                payload["preset_name"],
                payload["policy_profile"],
                payload["reference_profile"],
                payload["atom_bin"],
                payload["tpsa_bucket"],
                payload["ring_bucket"],
                payload["final_combined_dock"],
                payload["final_qed"],
                payload["final_sa"],
                payload["dual_high_aff"],
                payload["diversity"],
                payload["frontier_dock_count"],
                payload["frontier_balanced_count"],
                payload["selected_reason"],
                payload["report_json_path"],
                payload["selected_dock_ops_json"],
                payload["selected_balanced_ops_json"],
                payload["selected_lane_counts_json"],
            ),
        )
        conn.commit()


def sync_pair_memory_from_runs(path: Path) -> int:
    ensure_registry(path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT run_id, synergy_idx, pair_idx1, pair_idx2, status, validation_mode, run_eval,
                   archive_mode, difficulty_class, policy_profile, reference_profile,
                   preset_name, report_json_path
            FROM runs
            """
        ).fetchall()
    synced = 0
    for row in rows:
        report_path = Path(str(row["report_json_path"])) if row["report_json_path"] else None
        report_payload = maybe_load_json(report_path)
        if report_payload is None:
            continue
        payload = extract_pair_memory_row(dict(row), report_payload)
        if payload is None:
            continue
        upsert_pair_memory(path, payload)
        synced += 1
    return int(synced)


def choose_preset_with_pair_memory(
    base_difficulty: dict,
    archive_mode: str,
    validation_mode: str,
    reference_profile: str,
    reference_stats: Optional[dict],
    registry_path: Path,
    pair_memory_topk: int,
    pair_memory_min_score: float,
    enable_pair_memory_upgrade: bool,
) -> dict:
    difficulty_class = str(base_difficulty["difficulty_class"])
    query = {
        "archive_mode": str(archive_mode),
        "reference_profile": str(reference_profile),
        "difficulty_class": difficulty_class,
        "atom_bin": atom_bin_from_reference_stats(reference_stats),
        "tpsa_bucket": tpsa_bucket_from_reference_stats(reference_stats),
        "ring_bucket": ring_bucket_from_reference_stats(reference_stats),
    }
    pair_memory_hits = memory_bias.retrieve_similar_pairs(
        registry_path=registry_path,
        query=query,
        topk=pair_memory_topk,
        min_score=pair_memory_min_score,
    )
    preset_source = "base_classifier"
    pair_memory_upgrade_applied = False
    effective_difficulty = difficulty_class
    top_hits = pair_memory_hits[:3]
    hard_hits = [hit for hit in top_hits if str(hit.get("preset_name", "")) == "hard_fix4dock_v1"]
    medium_hits = [hit for hit in top_hits if str(hit.get("preset_name", "")) == "medium_adaptive_v1"]
    hard_avg_dock = None
    medium_avg_dock = None
    if hard_hits:
        hard_avg_dock = float(sum(_safe_float(hit.get("final_combined_dock"), 0.0) for hit in hard_hits) / len(hard_hits))
    if medium_hits:
        medium_avg_dock = float(sum(_safe_float(hit.get("final_combined_dock"), 0.0) for hit in medium_hits) / len(medium_hits))
    upgrade_reasons: List[str] = []
    if enable_pair_memory_upgrade and str(validation_mode) == "formal" and difficulty_class == "medium":
        if len(hard_hits) >= 2:
            upgrade_reasons.append("at_least_two_hard_hits")
        if hard_avg_dock is not None and medium_avg_dock is not None and hard_avg_dock <= medium_avg_dock - 0.5:
            upgrade_reasons.append("hard_avg_dock_better_by_0.5")
        strong_archive_free_hits = [
            hit
            for hit in top_hits
            if _safe_float(hit.get("final_combined_dock"), 0.0) <= -15.5
        ]
        if archive_mode == "archive_free" and len(strong_archive_free_hits) >= 2:
            upgrade_reasons.append("archive_free_two_strong_hits")
        if upgrade_reasons:
            effective_difficulty = "hard"
            pair_memory_upgrade_applied = True
            preset_source = "pair_memory_upgrade"
    decision_trace = {
        "base_difficulty_class": difficulty_class,
        "effective_difficulty_class": effective_difficulty,
        "pair_memory_hit_count": len(pair_memory_hits),
        "pair_memory_upgrade_applied": bool(pair_memory_upgrade_applied),
        "preset_source": preset_source,
        "validation_mode": str(validation_mode),
        "top3_hard_hit_count": len(hard_hits),
        "top3_medium_hit_count": len(medium_hits),
        "top3_hard_avg_combined_dock": hard_avg_dock,
        "top3_medium_avg_combined_dock": medium_avg_dock,
        "upgrade_reasons": upgrade_reasons,
    }
    return {
        "pair_memory_hits": pair_memory_hits,
        "pair_memory_hit_count": len(pair_memory_hits),
        "pair_memory_upgrade_applied": bool(pair_memory_upgrade_applied),
        "preset_source": preset_source,
        "effective_difficulty_class": effective_difficulty,
        "preset_name": str(PRESETS[effective_difficulty]["preset_name"]),
        "policy_profile": str(PRESETS[effective_difficulty]["policy_profile"]),
        "preset_values": dict(PRESETS[effective_difficulty]["preset_values"]),
        "preset_decision_trace": decision_trace,
    }


def build_plan(
    run_id: str,
    synergy_idx: int,
    pair_idx1: int,
    pair_idx2: int,
    archive_mode: str,
    validation_mode: str,
    registry_path: Path,
    pair_memory_topk: int = 5,
    pair_memory_min_score: float = 4.0,
    enable_pair_memory_upgrade: bool = True,
    enable_lane_memory_bias: bool = True,
    force_difficulty_class: Optional[str] = None,
) -> dict:
    ensure_registry(registry_path)
    sync_pair_memory_from_runs(registry_path)
    reference_stats = infer_reference_stats(pair_idx1, pair_idx2)
    reference_profile = infer_reference_profile(reference_stats)
    difficulty = classify_difficulty(archive_mode, reference_profile, reference_stats)
    pair_memory = choose_preset_with_pair_memory(
        base_difficulty=difficulty,
        archive_mode=archive_mode,
        validation_mode=validation_mode,
        reference_profile=reference_profile,
        reference_stats=reference_stats,
        registry_path=registry_path,
        pair_memory_topk=pair_memory_topk,
        pair_memory_min_score=pair_memory_min_score,
        enable_pair_memory_upgrade=enable_pair_memory_upgrade,
    )
    forced_override_applied = False
    forced_difficulty_class = str(force_difficulty_class or "").strip()
    if forced_difficulty_class:
        if forced_difficulty_class != "hard":
            raise ValueError(f"unsupported forced difficulty class: {forced_difficulty_class}")
        pair_memory = dict(pair_memory)
        pair_memory["preset_source"] = "forced_override"
        pair_memory["effective_difficulty_class"] = forced_difficulty_class
        pair_memory["preset_name"] = str(PRESETS[forced_difficulty_class]["preset_name"])
        pair_memory["policy_profile"] = str(PRESETS[forced_difficulty_class]["policy_profile"])
        pair_memory["preset_values"] = dict(PRESETS[forced_difficulty_class]["preset_values"])
        trace = dict(pair_memory.get("preset_decision_trace", {}))
        trace["effective_difficulty_class"] = forced_difficulty_class
        trace["preset_source"] = "forced_override"
        trace["forced_difficulty_class"] = forced_difficulty_class
        trace["forced_override_applied"] = True
        pair_memory["preset_decision_trace"] = trace
        forced_override_applied = True
    return {
        "run_id": run_id,
        "created_at": now_iso(),
        "synergy_idx": int(synergy_idx),
        "pair": [int(pair_idx1), int(pair_idx2)],
        "archive_mode": str(archive_mode),
        "validation_mode": str(validation_mode),
        "registry_path": str(registry_path.resolve()),
        "difficulty_class": str(difficulty["difficulty_class"]),
        "difficulty_score": int(difficulty["difficulty_score"]),
        "difficulty_reasons": list(difficulty["reasons"]),
        "effective_difficulty_class": str(pair_memory["effective_difficulty_class"]),
        "feature_source": "pair_intrinsic_assets",
        "intrinsic_profile": str(reference_profile),
        "intrinsic_features": reference_stats,
        "reference_profile": str(reference_profile),
        "reference_stats": reference_stats,
        "target_atom_count": int(target_atom_count_from_reference_stats(reference_stats)),
        "atom_bin": int(atom_bin_from_reference_stats(reference_stats)),
        "tpsa_bucket": int(tpsa_bucket_from_reference_stats(reference_stats)),
        "ring_bucket": int(ring_bucket_from_reference_stats(reference_stats)),
        "pair_memory_topk": int(pair_memory_topk),
        "pair_memory_min_score": float(pair_memory_min_score),
        "enable_pair_memory_upgrade": bool(enable_pair_memory_upgrade),
        "enable_lane_memory_bias": bool(enable_lane_memory_bias),
        "pair_memory_hits": list(pair_memory["pair_memory_hits"]),
        "pair_memory_hit_count": int(pair_memory["pair_memory_hit_count"]),
        "pair_memory_upgrade_applied": bool(pair_memory["pair_memory_upgrade_applied"]),
        "preset_source": str(pair_memory["preset_source"]),
        "preset_decision_trace": dict(pair_memory["preset_decision_trace"]),
        "preset_name": str(pair_memory["preset_name"]),
        "policy_profile": str(pair_memory["policy_profile"]),
        "preset_values": dict(pair_memory["preset_values"]),
        "forced_difficulty_class": forced_difficulty_class or None,
        "forced_override_applied": bool(forced_override_applied),
    }


def ensure_registry(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT,
                started_at TEXT,
                finished_at TEXT,
                status TEXT,
                synergy_idx INTEGER,
                pair_idx1 INTEGER,
                pair_idx2 INTEGER,
                validation_mode TEXT,
                difficulty_class TEXT,
                policy_profile TEXT,
                reference_profile TEXT,
                archive_mode TEXT,
                preset_name TEXT,
                run_plan_path TEXT,
                result_tag TEXT,
                run_eval INTEGER,
                vina_seed INTEGER,
                frontier_sample_pt TEXT,
                final_sample_pt TEXT,
                report_json_path TEXT,
                code_snapshot TEXT,
                final_metrics_json TEXT,
                time_stats_json TEXT,
                notes_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                stage TEXT NOT NULL,
                payload_json TEXT,
                FOREIGN KEY (run_id) REFERENCES runs (run_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pair_memory (
                run_id TEXT PRIMARY KEY,
                synergy_idx INTEGER,
                pair_idx1 INTEGER,
                pair_idx2 INTEGER,
                archive_mode TEXT,
                difficulty_class TEXT,
                preset_name TEXT,
                policy_profile TEXT,
                reference_profile TEXT,
                atom_bin INTEGER,
                tpsa_bucket INTEGER,
                ring_bucket INTEGER,
                final_combined_dock REAL,
                final_qed REAL,
                final_sa REAL,
                dual_high_aff REAL,
                diversity REAL,
                frontier_dock_count INTEGER,
                frontier_balanced_count INTEGER,
                selected_reason TEXT,
                report_json_path TEXT,
                selected_dock_ops_json TEXT,
                selected_balanced_ops_json TEXT,
                selected_lane_counts_json TEXT
            )
            """
        )
        conn.commit()


def record_event(path: Path, run_id: str, stage: str, payload: Optional[dict]) -> None:
    path = Path(path)
    ensure_registry(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO events (run_id, created_at, stage, payload_json) VALUES (?, ?, ?, ?)",
            (run_id, now_iso(), stage, json.dumps(payload or {}, sort_keys=True)),
        )
        conn.commit()


def register_run_start(
    path: Path,
    plan: dict,
    plan_json_path: Path,
    result_tag: str,
    run_eval: bool,
    vina_seed: int,
) -> None:
    path = Path(path)
    ensure_registry(path)
    pair_idx1, pair_idx2 = [int(x) for x in plan["pair"]]
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, created_at, started_at, finished_at, status,
                synergy_idx, pair_idx1, pair_idx2, validation_mode,
                difficulty_class, policy_profile, reference_profile,
                archive_mode, preset_name, run_plan_path, result_tag,
                run_eval, vina_seed, notes_json
            ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                started_at=excluded.started_at,
                status=excluded.status,
                validation_mode=excluded.validation_mode,
                difficulty_class=excluded.difficulty_class,
                policy_profile=excluded.policy_profile,
                reference_profile=excluded.reference_profile,
                archive_mode=excluded.archive_mode,
                preset_name=excluded.preset_name,
                run_plan_path=excluded.run_plan_path,
                result_tag=excluded.result_tag,
                run_eval=excluded.run_eval,
                vina_seed=excluded.vina_seed,
                notes_json=excluded.notes_json
            """,
            (
                plan["run_id"],
                plan["created_at"],
                now_iso(),
                "running",
                int(plan["synergy_idx"]),
                pair_idx1,
                pair_idx2,
                str(plan["validation_mode"]),
                str(plan["difficulty_class"]),
                str(plan["policy_profile"]),
                str(plan["reference_profile"]),
                str(plan["archive_mode"]),
                str(plan["preset_name"]),
                str(plan_json_path.resolve()),
                str(result_tag),
                int(bool(run_eval)),
                int(vina_seed),
                json.dumps(
                    {
                        "difficulty_score": plan.get("difficulty_score"),
                        "difficulty_reasons": plan.get("difficulty_reasons", []),
                        "reference_stats": plan.get("reference_stats"),
                        "preset_values": plan.get("preset_values", {}),
                    },
                    sort_keys=True,
                ),
            ),
        )
        conn.commit()
    record_event(
        path,
        str(plan["run_id"]),
        "run_started",
        {
            "plan_json_path": str(plan_json_path.resolve()),
            "result_tag": str(result_tag),
            "run_eval": bool(run_eval),
            "vina_seed": int(vina_seed),
        },
    )


def register_run_finish(
    path: Path,
    run_id: str,
    status: str,
    report_json_path: Optional[Path] = None,
    final_sample_pt: Optional[Path] = None,
    frontier_sample_pt: Optional[Path] = None,
    code_snapshot: Optional[str] = None,
    final_metrics: Optional[dict] = None,
    time_stats: Optional[dict] = None,
    notes: Optional[dict] = None,
    report_payload: Optional[dict] = None,
) -> None:
    path = Path(path)
    ensure_registry(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            UPDATE runs SET
                finished_at=?,
                status=?,
                report_json_path=COALESCE(?, report_json_path),
                final_sample_pt=COALESCE(?, final_sample_pt),
                frontier_sample_pt=COALESCE(?, frontier_sample_pt),
                code_snapshot=COALESCE(?, code_snapshot),
                final_metrics_json=COALESCE(?, final_metrics_json),
                time_stats_json=COALESCE(?, time_stats_json),
                notes_json=COALESCE(?, notes_json)
            WHERE run_id=?
            """,
            (
                now_iso(),
                str(status),
                str(report_json_path.resolve()) if report_json_path is not None else None,
                str(final_sample_pt.resolve()) if final_sample_pt is not None else None,
                str(frontier_sample_pt.resolve()) if frontier_sample_pt is not None else None,
                code_snapshot,
                json.dumps(final_metrics, sort_keys=True) if final_metrics is not None else None,
                json.dumps(time_stats, sort_keys=True) if time_stats is not None else None,
                json.dumps(notes, sort_keys=True) if notes is not None else None,
                str(run_id),
            ),
        )
        conn.commit()
    record_event(
        path,
        str(run_id),
        "run_finished",
        {
            "status": str(status),
            "report_json_path": str(report_json_path.resolve()) if report_json_path is not None else None,
            "final_sample_pt": str(final_sample_pt.resolve()) if final_sample_pt is not None else None,
        },
    )
    report_data = report_payload if isinstance(report_payload, dict) else maybe_load_json(report_json_path)
    if report_data is not None:
        run_row = {
            "run_id": str(run_id),
            "synergy_idx": report_data.get("synergy_idx"),
            "pair_idx1": list(report_data.get("pair", []))[0] if len(list(report_data.get("pair", []))) >= 1 else None,
            "pair_idx2": list(report_data.get("pair", []))[1] if len(list(report_data.get("pair", []))) >= 2 else None,
            "status": status,
            "validation_mode": report_data.get("validation_mode"),
            "run_eval": 1 if report_data.get("run_eval") else 0,
            "archive_mode": report_data.get("archive_mode"),
            "difficulty_class": report_data.get("effective_difficulty_class") or report_data.get("difficulty_class"),
            "policy_profile": report_data.get("policy_profile"),
            "reference_profile": report_data.get("reference_profile"),
            "preset_name": report_data.get("preset_name"),
            "report_json_path": str(report_json_path.resolve()) if report_json_path is not None else None,
        }
        payload = extract_pair_memory_row(run_row, report_data)
        if payload is not None:
            upsert_pair_memory(path, payload)


def emit_shell_assignments(plan: dict, plan_json_path: Path) -> str:
    assignments = {
        "SMAN9_RUN_ID": str(plan["run_id"]),
        "SMAN9_RUN_REGISTRY_PATH": str(Path(plan["registry_path"]).resolve()),
        "SMAN9_RUN_PLAN_PATH": str(plan_json_path.resolve()),
        "SMAN9_ARCHIVE_MODE": str(plan["archive_mode"]),
        "SMAN9_DIFFICULTY_CLASS": str(plan["difficulty_class"]),
        "SMAN9_EFFECTIVE_DIFFICULTY_CLASS": str(plan["effective_difficulty_class"]),
        "SMAN9_POLICY_PROFILE": str(plan["policy_profile"]),
        "SMAN9_REFERENCE_PROFILE": str(plan["reference_profile"]),
        "SMAN9_PRESET_NAME": str(plan["preset_name"]),
        "SMAN9_PAIR_MEMORY_HIT_COUNT": str(plan["pair_memory_hit_count"]),
        "SMAN9_PRESET_DECISION_TRACE": json.dumps(plan["preset_decision_trace"], ensure_ascii=True, sort_keys=True),
        "SMAN9_PRESET_SOURCE": str(plan["preset_source"]),
        "SMAN9_ENABLE_LANE_MEMORY_BIAS": "true" if bool(plan["enable_lane_memory_bias"]) else "false",
        "SMAN10_FORCED_OVERRIDE_APPLIED": "true" if bool(plan.get("forced_override_applied")) else "false",
    }
    if plan.get("forced_difficulty_class"):
        assignments["SMAN10_FORCED_DIFFICULTY_CLASS"] = str(plan["forced_difficulty_class"])
    for field in PRESET_FIELDS:
        assignments[f"SMAN9_PRESET_{field}"] = str(plan["preset_values"][field])
    return "\n".join(f"{key}={shlex.quote(str(value))}" for key, value in assignments.items())


def cmd_plan(args: argparse.Namespace) -> int:
    registry_path = Path(args.registry_path)
    plan = build_plan(
        run_id=str(args.run_id),
        synergy_idx=int(args.synergy_idx),
        pair_idx1=int(args.pair_idx1),
        pair_idx2=int(args.pair_idx2),
        archive_mode=str(args.archive_mode),
        validation_mode=str(args.validation_mode),
        registry_path=registry_path,
        pair_memory_topk=int(args.pair_memory_topk),
        pair_memory_min_score=float(args.pair_memory_min_score),
        enable_pair_memory_upgrade=bool(str2bool(args.enable_pair_memory_upgrade)),
        enable_lane_memory_bias=bool(str2bool(args.enable_lane_memory_bias)),
        force_difficulty_class=args.force_difficulty_class,
    )
    plan_json_path = Path(args.plan_json_path)
    plan_json_path.parent.mkdir(parents=True, exist_ok=True)
    plan_json_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(emit_shell_assignments(plan, plan_json_path))
    return 0


def cmd_register_start(args: argparse.Namespace) -> int:
    plan_json_path = Path(args.plan_json_path)
    plan = json.loads(plan_json_path.read_text())
    register_run_start(
        path=Path(args.registry_path),
        plan=plan,
        plan_json_path=plan_json_path,
        result_tag=str(args.result_tag),
        run_eval=bool(str(args.run_eval).lower() == "true"),
        vina_seed=int(args.vina_seed),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--run_id", required=True)
    plan_parser.add_argument("--synergy_idx", type=int, required=True)
    plan_parser.add_argument("--pair_idx1", type=int, required=True)
    plan_parser.add_argument("--pair_idx2", type=int, required=True)
    plan_parser.add_argument("--archive_mode", choices=("archive_seeded", "archive_free"), required=True)
    plan_parser.add_argument("--validation_mode", choices=("quick", "formal"), required=True)
    plan_parser.add_argument("--registry_path", required=True)
    plan_parser.add_argument("--plan_json_path", required=True)
    plan_parser.add_argument("--pair_memory_topk", type=int, default=5)
    plan_parser.add_argument("--pair_memory_min_score", type=float, default=4.0)
    plan_parser.add_argument("--enable_pair_memory_upgrade", default="true")
    plan_parser.add_argument("--enable_lane_memory_bias", default="true")
    plan_parser.add_argument("--force_difficulty_class", choices=("hard",), default=None)
    plan_parser.set_defaults(func=cmd_plan)

    start_parser = subparsers.add_parser("register-start")
    start_parser.add_argument("--registry_path", required=True)
    start_parser.add_argument("--plan_json_path", required=True)
    start_parser.add_argument("--result_tag", required=True)
    start_parser.add_argument("--run_eval", required=True)
    start_parser.add_argument("--vina_seed", type=int, required=True)
    start_parser.set_defaults(func=cmd_register_start)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
