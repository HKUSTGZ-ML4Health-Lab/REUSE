#!/usr/bin/env python
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import Chem


DOCK_LANES = {"dock_edit_lane", "dock_family_boost_lane"}
BALANCED_LANES = {"balanced_edit_lane"}


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _load_json_field(value: object, default):
    if value in (None, ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return default


def _hetero_count(mol) -> int:
    if mol is None:
        return 0
    return int(sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6)))


def _ring_count(mol) -> int:
    if mol is None:
        return 0
    try:
        return int(mol.GetRingInfo().NumRings())
    except Exception:
        return 0


def _bucket_int(value: object, width: int) -> int:
    width = max(1, int(width))
    return int(max(0, _safe_int(value, 0)) // width)


def build_parent_memory_query(parent_record: dict) -> dict:
    parent_record = dict(parent_record or {})
    mol = parent_record.get("mol")
    return {
        "weak_target": str(parent_record.get("weak_target", "target_b")),
        "chem_fragile": bool(parent_record.get("chem_fragile", False)),
        "hetero_bucket": _bucket_int(_hetero_count(mol), 2),
        "ring_bucket": _bucket_int(_ring_count(mol), 1),
    }


def load_action_memory(path_hint: str) -> List[dict]:
    path = str(path_hint or "").strip()
    if not path:
        return []
    memory_path = Path(path)
    if not memory_path.exists():
        return []
    records: List[dict] = []
    with memory_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records


def _action_match_score(query: dict, proposal: dict, record: dict, source_lane: str) -> float:
    score = 0.0
    if str(record.get("weak_target", "")) == str(query.get("weak_target", "")):
        score += 2.0
    if bool(record.get("chem_fragile", False)) == bool(query.get("chem_fragile", False)):
        score += 1.0
    if _safe_int(record.get("hetero_bucket", -1), -1) == _safe_int(query.get("hetero_bucket", -2), -2):
        score += 1.0
    if _safe_int(record.get("ring_bucket", -1), -1) == _safe_int(query.get("ring_bucket", -2), -2):
        score += 1.0
    if str(record.get("operation", "")) == str(proposal.get("edit_operation", "")):
        score += 3.0
    else:
        return 0.0
    if str(record.get("site_hint", "")) == str(proposal.get("edit_site_hint", "")):
        score += 2.0
    if str(record.get("intent", "")) == str(proposal.get("edit_intent", "")):
        score += 1.0
    full_dock_margin = max(0.0, _safe_float(record.get("full_dock_margin"), 0.0))
    score += min(2.0, full_dock_margin)
    if source_lane == "balanced_edit_lane" and _safe_float(record.get("chem_margin"), 0.0) > 0.0:
        score += 1.0
    return float(score)


def retrieve_action_memory_hits(
    parent_record: dict,
    proposal: dict,
    source_lane: str,
    path_hint: str,
    topk: int = 5,
) -> List[dict]:
    query = build_parent_memory_query(parent_record)
    scored: List[Tuple[float, dict]] = []
    for record in load_action_memory(path_hint):
        score = _action_match_score(query, proposal, record, source_lane)
        if score <= 0.0:
            continue
        item = dict(record)
        item["memory_match_score"] = float(score)
        scored.append((float(score), item))
    scored.sort(
        key=lambda item: (
            item[0],
            max(0.0, _safe_float(item[1].get("full_dock_margin"), 0.0)),
            max(0.0, _safe_float(item[1].get("chem_margin"), 0.0)),
        ),
        reverse=True,
    )
    return [dict(item[1]) for item in scored[: max(0, int(topk))]]


def _quality_bonus(hit: dict) -> float:
    combined_dock = _safe_float(hit.get("final_combined_dock"), 0.0)
    dock_bonus = max(0.0, min(2.0, (-combined_dock - 14.0)))
    chem_bonus = 1.0 if _safe_float(hit.get("final_qed"), 0.0) >= 0.55 and _safe_float(hit.get("final_sa"), 0.0) >= 0.55 else 0.0
    return float(dock_bonus + chem_bonus)


def retrieve_similar_pairs(
    registry_path: str | Path,
    query: dict,
    topk: int = 5,
    min_score: float = 4.0,
) -> List[dict]:
    path = Path(registry_path)
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        try:
            rows = conn.execute(
                """
                SELECT
                    run_id,
                    synergy_idx,
                    pair_idx1,
                    pair_idx2,
                    archive_mode,
                    difficulty_class,
                    preset_name,
                    policy_profile,
                    reference_profile,
                    atom_bin,
                    tpsa_bucket,
                    ring_bucket,
                    final_combined_dock,
                    final_qed,
                    final_sa,
                    dual_high_aff,
                    diversity,
                    frontier_dock_count,
                    frontier_balanced_count,
                    selected_reason,
                    report_json_path,
                    selected_dock_ops_json,
                    selected_balanced_ops_json,
                    selected_lane_counts_json
                FROM pair_memory
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    hits: List[dict] = []
    for row in rows:
        item = {
            "run_id": row[0],
            "synergy_idx": row[1],
            "pair_idx1": row[2],
            "pair_idx2": row[3],
            "archive_mode": row[4],
            "difficulty_class": row[5],
            "preset_name": row[6],
            "policy_profile": row[7],
            "reference_profile": row[8],
            "atom_bin": row[9],
            "tpsa_bucket": row[10],
            "ring_bucket": row[11],
            "final_combined_dock": row[12],
            "final_qed": row[13],
            "final_sa": row[14],
            "dual_high_aff": row[15],
            "diversity": row[16],
            "frontier_dock_count": row[17],
            "frontier_balanced_count": row[18],
            "selected_reason": row[19],
            "report_json_path": row[20],
            "selected_dock_ops": _load_json_field(row[21], []),
            "selected_balanced_ops": _load_json_field(row[22], []),
            "selected_lane_counts": _load_json_field(row[23], {}),
        }
        score = 0.0
        if str(item.get("archive_mode")) == str(query.get("archive_mode")):
            score += 3.0
        if str(item.get("reference_profile")) == str(query.get("reference_profile")):
            score += 3.0
        if str(item.get("difficulty_class")) == str(query.get("difficulty_class")):
            score += 2.0
        if _safe_int(item.get("atom_bin"), -1) == _safe_int(query.get("atom_bin"), -2):
            score += 1.0
        if _safe_int(item.get("tpsa_bucket"), -1) == _safe_int(query.get("tpsa_bucket"), -2):
            score += 1.0
        if _safe_int(item.get("ring_bucket"), -1) == _safe_int(query.get("ring_bucket"), -2):
            score += 1.0
        score += _quality_bonus(item)
        if score < float(min_score):
            continue
        item["similarity_score"] = float(score)
        hits.append(item)
    hits.sort(
        key=lambda item: (
            _safe_float(item.get("similarity_score"), 0.0),
            -_safe_float(item.get("final_combined_dock"), 0.0),
            _safe_float(item.get("final_qed"), 0.0),
            _safe_float(item.get("final_sa"), 0.0),
        ),
        reverse=True,
    )
    return [dict(item) for item in hits[: max(0, int(topk))]]


def _proposal_summary(proposal: dict, memory_bias_score: Optional[float] = None) -> dict:
    return {
        "edit_operation": str(proposal.get("edit_operation", "")),
        "edit_site_hint": str(proposal.get("edit_site_hint", "")),
        "edit_intent": str(proposal.get("edit_intent", "")),
        "source_lane": str(proposal.get("source_lane", "")),
        "memory_bias_score": None if memory_bias_score is None else float(memory_bias_score),
    }


def _dominant_lane(hit: dict) -> Optional[str]:
    counts = dict(hit.get("selected_lane_counts") or {})
    dock_count = max(
        _safe_int(counts.get("dock"), 0),
        _safe_int(counts.get("dock_family_boost"), 0),
        _safe_int(counts.get("dock_family"), 0),
    )
    balanced_count = _safe_int(counts.get("balanced"), 0)
    if dock_count == 0 and balanced_count == 0:
        return None
    return "dock_edit_lane" if dock_count >= balanced_count else "balanced_edit_lane"


def _pair_prior_score(source_lane: str, proposal: dict, pair_hits: Sequence[dict]) -> Tuple[float, List[dict]]:
    operation = str(proposal.get("edit_operation", ""))
    matches: List[dict] = []
    total = 0.0
    for hit in pair_hits[:3]:
        op_pool = list(hit.get("selected_dock_ops", [])) if source_lane == "dock_edit_lane" else list(hit.get("selected_balanced_ops", []))
        if operation and operation in op_pool:
            total += 2.0
            matches.append(
                {
                    "source": "pair",
                    "run_id": str(hit.get("run_id", "")),
                    "preset_name": str(hit.get("preset_name", "")),
                    "matched_operation": operation,
                    "similarity_score": float(hit.get("similarity_score", 0.0)),
                }
            )
        dominant_lane = _dominant_lane(hit)
        if dominant_lane == source_lane:
            total += 1.0
    return float(total), matches


def rank_lane_proposals(
    parent_record: dict,
    source_lane: str,
    proposals: Sequence[dict],
    pair_memory_hits: Sequence[dict],
    action_memory_path: str,
    topk_matches: int = 5,
) -> Tuple[List[dict], dict]:
    proposals = [dict(item) for item in list(proposals or [])]
    before = [_proposal_summary(item) for item in proposals[:5]]
    parent_name = str(dict(parent_record or {}).get("name", ""))
    if source_lane not in {"dock_edit_lane", "balanced_edit_lane"} or not proposals:
        return proposals, {
            "parent_name": parent_name,
            "source_lane": source_lane,
            "top_proposals_before": before,
            "top_proposals_after": before,
            "top_memory_matches": [],
            "used_action_memory_count": 0,
            "used_pair_memory_count": 0,
        }

    scored: List[Tuple[Tuple[float, int], dict]] = []
    action_match_count = 0
    pair_match_count = 0
    aggregate_matches: List[dict] = []
    for idx, proposal in enumerate(proposals):
        pair_score, pair_matches = _pair_prior_score(source_lane, proposal, pair_memory_hits)
        action_hits = retrieve_action_memory_hits(
            parent_record=parent_record,
            proposal=proposal,
            source_lane=source_lane,
            path_hint=action_memory_path,
            topk=topk_matches,
        )
        action_score = 0.0
        if action_hits:
            action_match_count += 1
            action_score = max(_safe_float(item.get("memory_match_score"), 0.0) for item in action_hits)
        if pair_matches:
            pair_match_count += 1
            aggregate_matches.extend(pair_matches[:2])
        aggregate_matches.extend(
            {
                "source": "action",
                "operation": str(item.get("operation", "")),
                "site_hint": str(item.get("site_hint", "")),
                "intent": str(item.get("intent", "")),
                "memory_match_score": float(item.get("memory_match_score", 0.0)),
            }
            for item in action_hits[:2]
        )
        total_score = float(pair_score + action_score)
        proposal["memory_bias_score"] = float(total_score)
        proposal["memory_bias_pair_score"] = float(pair_score)
        proposal["memory_bias_action_score"] = float(action_score)
        proposal["memory_bias_action_hits"] = [dict(item) for item in action_hits[:topk_matches]]
        proposal["memory_bias_pair_matches"] = [dict(item) for item in pair_matches[:topk_matches]]
        scored.append(((-total_score, int(idx)), proposal))

    scored.sort(key=lambda item: item[0])
    ranked = [dict(item[1]) for item in scored]
    after = [_proposal_summary(item, memory_bias_score=item.get("memory_bias_score")) for item in ranked[:5]]
    aggregate_matches.sort(
        key=lambda item: (
            _safe_float(item.get("memory_match_score"), 0.0),
            _safe_float(item.get("similarity_score"), 0.0),
        ),
        reverse=True,
    )
    return ranked, {
        "parent_name": parent_name,
        "source_lane": source_lane,
        "top_proposals_before": before,
        "top_proposals_after": after,
        "top_memory_matches": aggregate_matches[:5],
        "used_action_memory_count": int(action_match_count),
        "used_pair_memory_count": int(pair_match_count),
    }

