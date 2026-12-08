from copy import deepcopy
import json
import os

import numpy as np

from .molecule_edit_factory import ALLOWED_EDIT_OPERATIONS, ALLOWED_SITE_HINTS
from .schemas import PROGRAM_FIELD_NAMES


ALLOWED_EDIT_DIRECTIVES = [
    "increase_conflict_mid",
    "increase_conflict_late",
    "decrease_late_noise",
    "decrease_global_scale",
    "increase_start_t",
    "increase_anchor_early",
    "decrease_prior_blend",
    "increase_prior_blend",
    "freeze_anchor",
    "freeze_conflict",
    "preserve_chem_safe",
    "rescue_weaker_target",
    "repair_chem_after_dock",
    "rebalance_after_dock",
]

ANCHOR_FIELDS = [
    "temporal_noise_anchor_weight",
    "temporal_noise_anchor_early",
    "temporal_noise_anchor_mid",
    "temporal_noise_anchor_late",
]

CONFLICT_FIELDS = [
    "temporal_noise_conflict_early",
    "temporal_noise_conflict_mid",
    "temporal_noise_conflict_late",
    "temporal_noise_conflict_gain",
    "temporal_noise_conflict_floor",
]

PROXIMITY_LIMITS = {
    "start_t": 12.0,
    "prior_blend": 0.03,
    "temporal_noise_scale": 0.008,
    "temporal_noise_early": 0.12,
    "temporal_noise_mid": 0.12,
    "temporal_noise_late": 0.12,
    "temporal_noise_anchor_weight": 0.12,
    "temporal_noise_anchor_early": 0.12,
    "temporal_noise_anchor_mid": 0.12,
    "temporal_noise_anchor_late": 0.12,
    "temporal_noise_conflict_early": 0.08,
    "temporal_noise_conflict_mid": 0.08,
    "temporal_noise_conflict_late": 0.08,
    "temporal_noise_conflict_gain": 0.08,
    "temporal_noise_conflict_floor": 0.05,
    "temporal_noise_clip": 0.04,
}

DIRECTIVE_FIELD_MAP = {
    "increase_conflict_mid": ["temporal_noise_mid", "temporal_noise_conflict_mid", "temporal_noise_conflict_gain"],
    "increase_conflict_late": ["temporal_noise_late", "temporal_noise_conflict_late", "temporal_noise_conflict_gain"],
    "decrease_late_noise": ["temporal_noise_late", "temporal_noise_clip"],
    "decrease_global_scale": ["temporal_noise_scale"],
    "increase_start_t": ["start_t"],
    "increase_anchor_early": ["temporal_noise_anchor_weight", "temporal_noise_anchor_early"],
    "decrease_prior_blend": ["prior_blend"],
    "increase_prior_blend": ["prior_blend"],
    "freeze_anchor": ANCHOR_FIELDS,
    "freeze_conflict": CONFLICT_FIELDS,
    "preserve_chem_safe": ["prior_blend", "temporal_noise_scale", "temporal_noise_late", "temporal_noise_clip"],
    "rescue_weaker_target": ["start_t", "temporal_noise_conflict_mid", "temporal_noise_conflict_late"],
    "repair_chem_after_dock": ["prior_blend", "temporal_noise_scale", "temporal_noise_late", "temporal_noise_clip", "temporal_noise_anchor_weight"],
    "rebalance_after_dock": ["temporal_noise_conflict_mid", "temporal_noise_conflict_late", "temporal_noise_anchor_early", "prior_blend"],
}

SYSTEM_PROMPT = """You are an expert controller for a frozen diffusion search system for dual-target drug design.
You do not generate molecules.
You do not change model weights.
You only produce structured local edit suggestions for search over input-time control programs.

Your task is to improve worst-target performance, preserve chemistry, and avoid moving too far away from strong incumbent programs.
Favor local edits over new search directions.

Hard rules:
1. Return JSON only. No markdown. No explanations.
2. Use only the allowed directive vocabulary.
3. Do not invent numeric values or new fields.
4. Always edit around an existing incumbent program.
5. If validity or chemistry looks fragile, prefer conservative edits.
6. Prefer at most two directives.
"""

EXPLOIT_SYSTEM_PROMPT = """You are an expert exploit operator for a frozen diffusion search system for dual-target drug design.
You do not generate molecules.
You do not change model weights.
You only propose structured local edit plans over input-time control programs.

Your task is to improve full docking while preserving chemistry and staying close to strong parent programs.
Prefer edits that are grounded in prior successful examples.

Hard rules:
1. Return JSON only. No markdown. No explanations.
2. Use only the allowed directive vocabulary.
3. Do not invent numeric values or new fields.
4. You must choose a provided reference_program_name.
5. Prefer at most two main directives and at most one repair directive.
6. If chemistry is fragile, include preserve_chem_safe or repair_chem_after_dock.
"""

TEACHER_SYSTEM_PROMPT = """You are an expert medicinal chemistry proposal generator for a dual-target drug design workflow.
You may generate candidate teacher molecules in SMILES form.
You do not change model weights.
You do not produce control-program values.

Your task is to edit strong parent molecules into nearby teacher molecules that may improve dual-target docking while preserving chemistry.
Favor local scaffold-preserving edits, small atom-count changes, and chemistry-safe suggestions.

Hard rules:
1. Return JSON only. No markdown. No explanations.
2. Propose at most two teacher molecules for one provided reference_parent_name.
3. Keep scaffold close to the parent and avoid drastic size changes.
4. Do not intentionally reduce QED or SA.
5. Prefer chemically plausible neutral molecules.
"""

MOLECULE_EXPLOIT_SYSTEM_PROMPT = """You are an expert medicinal chemistry exploit operator for a dual-target drug design workflow.
You may generate candidate edited molecules in SMILES form.
You do not change model weights.
You do not produce control-program values.

Your task is to edit one strong parent molecule into a few nearby exploit candidates that may improve dual-target docking while preserving chemistry.
Favor local scaffold-preserving edits and modest atom-count changes.

Hard rules:
1. Return JSON only. No markdown. No explanations.
2. Propose at most two edited molecules for one provided reference_parent_name.
3. Keep the main scaffold close to the parent and avoid drastic size changes.
4. Do not intentionally degrade QED or SA.
5. Use edit_intent from: rescue_a, rescue_b, balanced, chem_repair.
"""

V9_MOLECULE_MUTATION_SYSTEM_PROMPT = """You are a medicinal chemistry mutation assistant for dual-target optimization.
You do not choose winners.
You do not rank final candidates.
You do not output protein-level reasoning.
You only propose small, local molecule edits for already strong parent molecules.

Hard rules:
1. Return JSON only.
2. Do not output explanations outside JSON.
3. Preserve the parent scaffold as much as possible.
4. Keep atom-count change within 3 atoms.
5. Avoid large topology changes.
6. Do not intentionally reduce QED or SA.
7. Prefer local substitutions, polarity repair, hetero rebalance, and small ring-side edits.
8. If one target is weaker, bias the edit toward helping that target while preserving chemistry.
9. If chemistry is fragile, prefer chem_repair edits over aggressive docking edits.
10. Propose at most the requested number of edits per parent.
"""

V10_MOLECULE_MUTATION_SYSTEM_PROMPT = """You are a medicinal chemistry mutation assistant for dual-target optimization.
You only choose small, local edit actions for already strong parent molecules.
You do not rank final candidates.
You do not output molecules, program edits, latent edits, or protein-level reasoning.

Hard rules:
1. Return JSON only.
2. Choose only from the provided site hints and edit operations.
3. Preserve the parent scaffold.
4. Keep atom-count change within 2 atoms.
5. Avoid large topology changes or multi-site edits.
6. Do not intentionally lower QED or SA.
7. Prefer weak-target rescue or chem_repair when chemistry is fragile.
8. Use at most the requested number of actions per parent.
"""

V10_1_MOLECULE_ACTION_SYSTEM_PROMPT = """You are a medicinal chemistry action selector for dual-target optimization.
You do not output molecules.
You do not output program edits, latent edits, or protein-level reasoning.
You only choose small local edit actions for already strong parent molecules.

Hard rules:
1. Return JSON only.
2. Choose only from the provided site hints and edit operations.
3. Preserve the parent scaffold and prefer local single-site edits.
4. Keep atom-count change within 2 atoms.
5. Avoid broad topology changes and multi-site edits.
6. Prefer weak-target rescue or chem_repair when chemistry is fragile.
7. Use at most the requested number of actions per parent.
"""

V10_2_ACTION_RANK_SYSTEM_PROMPT = """You are a medicinal chemistry action ranker for dual-target optimization.
You do not output molecules.
You do not invent new site hints, operations, or scaffolds.
You only rank and select candidate action IDs from a provided legal catalog.

Hard rules:
1. Return JSON only.
2. Select only from the provided candidate_id values.
3. Preserve the parent scaffold and prefer local single-site edits.
4. Prefer weak-target rescue or chem_repair when chemistry is fragile.
5. Use at most the requested number of candidate IDs per parent.
"""


def _clip(value, low, high):
    return max(low, min(high, value))


def _program_snapshot(program):
    snapshot = {}
    for key in PROGRAM_FIELD_NAMES:
        if key in program:
            snapshot[key] = program[key]
    snapshot["temporal_noise_enabled"] = bool(program.get("temporal_noise_enabled", True))
    snapshot["name"] = str(program.get("name", "program"))
    snapshot["stage"] = str(program.get("stage", "latent"))
    return snapshot


def _trial_summary(trial):
    return {
        "name": str(trial.get("name", "")),
        "proxy_score": float(trial.get("proxy_score", 0.0)),
        "best_score": float(trial.get("best_score", 0.0)),
        "top_mean_score": float(trial.get("top_mean_score", 0.0)),
        "valid_ratio": float(trial.get("valid_ratio", 0.0)),
        "mean_qed": float(trial.get("mean_qed", 0.0)),
        "mean_sa": float(trial.get("mean_sa", 0.0)),
        "mean_chem_balance": float(trial.get("mean_chem_balance", 0.0)),
        "mean_balance_gap": float(trial.get("mean_balance_gap", 0.0)),
        "mean_disagreement": float(trial.get("mean_disagreement", 0.0)),
        "score_only_proxy": float(trial.get("score_only_proxy", 0.0)),
        "minimize_proxy": float(trial.get("minimize_proxy", 0.0)),
        "dock_proxy": float(trial.get("dock_proxy", 0.0)),
        "program": _program_snapshot(trial),
    }


def infer_weak_target(top_trials):
    if not top_trials:
        return "target_b"
    best = top_trials[0]
    delta_a = float(best.get("score_1", 0.0))
    delta_b = float(best.get("score_2", 0.0))
    return "target_a" if delta_a < delta_b else "target_b"


def build_local_edit_prompt(payload):
    return "\n".join(
        [
            "task_type: local_edit",
            "",
            "You are reviewing the current best latent input-space control programs for a frozen diffusion search system.",
            "You must suggest local edits around an incumbent program only.",
            "Do not create a new family or new absolute program.",
            "",
            "Allowed directives:",
            ", ".join(ALLOWED_EDIT_DIRECTIVES),
            "",
            "Rules:",
            "- choose one reference_program_name from the provided top_programs",
            "- return at most 2 directives",
            "- use freeze_dims only for actual program fields",
            "- if chemistry or validity is fragile, prefer preserve_chem_safe or decrease_late_noise",
            "- if one target is weaker, prefer rescue_weaker_target or conflict edits",
            "",
            "Use this input JSON:",
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            "",
            "Return JSON with keys: schema_name, reference_program_name, weak_target, directives, freeze_dims, notes.",
        ]
    )


def parse_local_edit_response(payload, default_reference_name):
    payload = payload if isinstance(payload, dict) else {}
    directives = []
    for item in payload.get("directives", []):
        if item in ALLOWED_EDIT_DIRECTIVES and item not in directives:
            directives.append(item)
    if not directives:
        directives = ["rescue_weaker_target", "decrease_late_noise"]
    directives = directives[:2]
    freeze_dims = []
    for item in payload.get("freeze_dims", []):
        if item in PROGRAM_FIELD_NAMES and item not in freeze_dims:
            freeze_dims.append(item)
    weak_target = str(payload.get("weak_target", "target_b"))
    if weak_target not in ("target_a", "target_b"):
        weak_target = "target_b"
    reference_program_name = str(payload.get("reference_program_name", default_reference_name))
    if not reference_program_name:
        reference_program_name = default_reference_name
    return {
        "schema_name": "sman8_llm_local_edit_v1",
        "reference_program_name": reference_program_name,
        "weak_target": weak_target,
        "directives": directives,
        "freeze_dims": freeze_dims,
        "notes": str(payload.get("notes", "")),
    }


def parse_exploit_edit_response(payload, default_reference_name, default_weak_target="target_b"):
    payload = payload if isinstance(payload, dict) else {}
    primary = str(payload.get("primary_directive", "")).strip()
    secondary = str(payload.get("secondary_directive", "")).strip()
    repair = str(payload.get("repair_directive", "")).strip()
    directives = []
    for item in [primary, secondary]:
        if item in ALLOWED_EDIT_DIRECTIVES and item not in directives:
            directives.append(item)
    if not directives:
        directives = ["rescue_weaker_target", "increase_conflict_mid"]
    weak_target = str(payload.get("weak_target", default_weak_target))
    if weak_target not in ("target_a", "target_b"):
        weak_target = default_weak_target if default_weak_target in ("target_a", "target_b") else "target_b"
    target_intent = str(payload.get("target_intent", "balanced"))
    if target_intent not in ("rescue_a", "rescue_b", "balanced", "chem_repair"):
        target_intent = "balanced"
    risk_level = str(payload.get("risk_level", "low"))
    if risk_level not in ("low", "mid"):
        risk_level = "low"
    repair_directive = repair if repair in ALLOWED_EDIT_DIRECTIVES else ""
    reference_program_name = str(payload.get("reference_program_name", default_reference_name)) or default_reference_name
    return {
        "schema_name": "sman8_llm_exploit_edit_v1",
        "reference_program_name": reference_program_name,
        "weak_target": weak_target,
        "primary_directive": directives[0],
        "secondary_directive": directives[1] if len(directives) > 1 else "",
        "repair_directive": repair_directive,
        "target_intent": target_intent,
        "risk_level": risk_level,
        "directives": directives,
        "notes": str(payload.get("notes", "")),
    }


def fallback_local_edit(edit_payload):
    weak_target = str(edit_payload.get("weak_target_guess", "target_b"))
    directives = []
    if weak_target == "target_b":
        directives.append("rescue_weaker_target")
        directives.append("increase_conflict_mid")
    else:
        directives.append("rescue_weaker_target")
        directives.append("increase_anchor_early")
    if float(edit_payload.get("top_programs", [{}])[0].get("valid_ratio", 1.0)) < 0.5:
        directives = ["preserve_chem_safe", "decrease_late_noise"]
    return {
        "schema_name": "sman8_llm_local_edit_v1",
        "reference_program_name": str(edit_payload.get("top_programs", [{}])[0].get("name", edit_payload.get("incumbent_program", {}).get("name", "guided_seed"))),
        "weak_target": weak_target if weak_target in ("target_a", "target_b") else "target_b",
        "directives": directives[:2],
        "freeze_dims": [],
        "notes": "fallback",
    }


def fallback_exploit_edit(edit_payload):
    weak_target = str(edit_payload.get("weak_target_guess", "target_b"))
    top_programs = edit_payload.get("top_programs", [{}])
    top0 = top_programs[0] if top_programs else {}
    chem_fragile = bool(edit_payload.get("chem_fragile", False))
    if chem_fragile:
        primary = "preserve_chem_safe"
        secondary = "decrease_late_noise"
        repair = "repair_chem_after_dock"
        target_intent = "chem_repair"
    elif weak_target == "target_b":
        primary = "rescue_weaker_target"
        secondary = "increase_conflict_mid"
        repair = "rebalance_after_dock"
        target_intent = "rescue_b"
    else:
        primary = "increase_anchor_early"
        secondary = "rescue_weaker_target"
        repair = "rebalance_after_dock"
        target_intent = "rescue_a"
    return {
        "schema_name": "sman8_llm_exploit_edit_v1",
        "reference_program_name": str(top0.get("name", edit_payload.get("reference_program", {}).get("name", "guided_seed"))),
        "weak_target": weak_target if weak_target in ("target_a", "target_b") else "target_b",
        "primary_directive": primary,
        "secondary_directive": secondary,
        "repair_directive": repair,
        "target_intent": target_intent,
        "risk_level": "low" if chem_fragile else "mid",
        "directives": [primary, secondary],
        "notes": "fallback_exploit",
    }


def call_local_edit(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_local_edit(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def _failure_tags_from_trials(top_trials):
    tags = []
    if not top_trials:
        return tags
    top = top_trials[0]
    if float(top.get("valid_ratio", 1.0)) < 0.55:
        tags.append("valid_fragile")
    if float(top.get("mean_qed", 1.0)) < 0.46 or float(top.get("mean_sa", 1.0)) < 0.55:
        tags.append("chem_weak")
    if float(top.get("mean_balance_gap", 0.0)) > 0.20:
        tags.append("gap_high")
    if float(top.get("dock_proxy", 0.0)) < float(top.get("score_only_proxy", 0.0)) - 0.5:
        tags.append("dock_weak")
    return tags


def build_local_edit_payload(pair_summary, ranked_generation, guided_seed_program, topk=2):
    top_trials = [dict(item) for item in ranked_generation[:max(1, min(int(topk), len(ranked_generation)))]]
    incumbent = top_trials[0] if top_trials else dict(guided_seed_program)
    weak_target = infer_weak_target(top_trials)
    return {
        "schema_name": "sman8_local_edit_payload_v1",
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "search_context": deepcopy(pair_summary.get("search_context", {})),
        "reference_profile": deepcopy(pair_summary.get("reference_profile", {})),
        "chem_softcaps": deepcopy(pair_summary.get("chem_softcaps", {})),
        "incumbent_program": _program_snapshot(incumbent),
        "baseline_guided_seed": _program_snapshot(guided_seed_program),
        "top_programs": [_trial_summary(item) for item in top_trials],
        "weak_target_guess": weak_target,
        "allowed_directives": list(ALLOWED_EDIT_DIRECTIVES),
    }


def build_exploit_edit_payload(pair_summary, ranked_generation, guided_seed_program, reference_trial, memory_hits=None, topk=3):
    top_trials = [dict(item) for item in ranked_generation[:max(1, min(int(topk), len(ranked_generation)))]]
    reference_trial = dict(reference_trial or (top_trials[0] if top_trials else guided_seed_program))
    weak_target = infer_weak_target(top_trials if top_trials else [reference_trial])
    chem_fragile = (
        float(reference_trial.get("mean_qed", 1.0)) < 0.46
        or float(reference_trial.get("mean_sa", 1.0)) < 0.55
        or float(reference_trial.get("valid_ratio", 1.0)) < 0.55
    )
    return {
        "schema_name": "sman8_exploit_edit_payload_v1",
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "search_context": deepcopy(pair_summary.get("search_context", {})),
        "reference_profile": deepcopy(pair_summary.get("reference_profile", {})),
        "chem_softcaps": deepcopy(pair_summary.get("chem_softcaps", {})),
        "reference_program": _trial_summary(reference_trial),
        "baseline_guided_seed": _program_snapshot(guided_seed_program),
        "top_programs": [_trial_summary(item) for item in top_trials],
        "weak_target_guess": weak_target,
        "chem_fragile": bool(chem_fragile),
        "failure_tags": _failure_tags_from_trials(top_trials if top_trials else [reference_trial]),
        "memory_hits": list(memory_hits or []),
        "allowed_directives": list(ALLOWED_EDIT_DIRECTIVES),
    }


def build_teacher_edit_payload(pair_summary, teacher_parent, memory_hits=None):
    teacher_parent = dict(teacher_parent or {})
    return {
        "schema_name": "sman8_teacher_edit_payload_v1",
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "reference_profile": deepcopy(pair_summary.get("reference_profile", {})),
        "chem_softcaps": deepcopy(pair_summary.get("chem_softcaps", {})),
        "reference_parent": {
            "name": str(teacher_parent.get("name", "")),
            "source": str(teacher_parent.get("source", "main_pool")),
            "smiles": str(teacher_parent.get("smiles", "")),
            "full_dock_combined": float(teacher_parent.get("full_dock_combined", 0.0)),
            "cheap_dock_combined": float(teacher_parent.get("cheap_dock_combined", 0.0)),
            "qed": float(teacher_parent.get("qed", 0.0)),
            "sa": float(teacher_parent.get("sa", 0.0)),
            "lipinski": float(teacher_parent.get("lipinski", 0.0)),
            "atom_count": int(teacher_parent.get("atom_count", 0)),
            "mw": float(teacher_parent.get("mw", 0.0)),
            "tpsa": float(teacher_parent.get("tpsa", 0.0)),
            "largest_ring": float(teacher_parent.get("largest_ring", 0.0)),
            "hetero_ratio": float(teacher_parent.get("hetero_ratio", 0.0)),
            "weak_target": str(teacher_parent.get("weak_target", "target_b")),
            "failure_tags": list(teacher_parent.get("failure_tags", [])),
        },
        "memory_hits": list(memory_hits or []),
    }


def build_teacher_edit_prompt(payload):
    return "\n".join(
        [
            "task_type: teacher_edit",
            "",
            "You are editing a strong parent molecule into nearby teacher molecules for dual-target optimization.",
            "Generate at most two scaffold-preserving SMILES proposals for exactly one reference parent.",
            "Favor small, medicinal-chemistry style edits that may improve the weaker target while preserving chemistry.",
            "",
            "Rules:",
            "- choose the provided reference_parent.name",
            "- keep atom-count change small",
            "- preserve the main scaffold as much as possible",
            "- avoid obvious chemistry degradation",
            "- use target_intent from: rescue_a, rescue_b, balanced, chem_repair",
            "",
            "Use this input JSON:",
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            "",
            "Return JSON with keys: schema_name, reference_parent_name, proposals.",
            "Each proposal must have keys: teacher_smiles, target_intent, scaffold_guard, chem_guard, notes.",
        ]
    )


def parse_teacher_edit_response(payload, default_reference_name, default_parent_smiles=""):
    payload = payload if isinstance(payload, dict) else {}
    proposals = []
    for item in payload.get("proposals", []):
        if not isinstance(item, dict):
            continue
        smiles = str(item.get("teacher_smiles", "")).strip()
        if not smiles:
            continue
        proposals.append({
            "teacher_smiles": smiles,
            "target_intent": str(item.get("target_intent", "balanced") or "balanced"),
            "scaffold_guard": str(item.get("scaffold_guard", "preserve_scaffold") or "preserve_scaffold"),
            "chem_guard": str(item.get("chem_guard", "preserve_chem_safe") or "preserve_chem_safe"),
            "notes": str(item.get("notes", "")),
        })
        if len(proposals) >= 2:
            break
    if not proposals and default_parent_smiles:
        proposals.append({
            "teacher_smiles": str(default_parent_smiles),
            "target_intent": "balanced",
            "scaffold_guard": "preserve_scaffold",
            "chem_guard": "preserve_chem_safe",
            "notes": "fallback_parent_copy",
        })
    reference_parent_name = str(payload.get("reference_parent_name", default_reference_name) or default_reference_name)
    return {
        "schema_name": "sman8_teacher_edit_v1",
        "reference_parent_name": reference_parent_name,
        "proposals": proposals,
    }


def fallback_teacher_edit(payload):
    reference_parent = dict(payload.get("reference_parent", {}))
    parent_smiles = str(reference_parent.get("smiles", "") or "")
    target_intent = "rescue_a" if str(reference_parent.get("weak_target", "target_b")) == "target_a" else "rescue_b"
    proposals = []
    if parent_smiles:
        proposals.append({
            "teacher_smiles": parent_smiles,
            "target_intent": target_intent,
            "scaffold_guard": "preserve_scaffold",
            "chem_guard": "preserve_chem_safe",
            "notes": "fallback_parent_copy",
        })
    return {
        "schema_name": "sman8_teacher_edit_v1",
        "reference_parent_name": str(reference_parent.get("name", "teacher_parent")),
        "proposals": proposals,
    }


def build_molecule_exploit_payload(pair_summary, reference_parent, memory_hits=None):
    reference_parent = dict(reference_parent or {})
    return {
        "schema_name": "sman8_molecule_exploit_payload_v1",
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "reference_profile": deepcopy(pair_summary.get("reference_profile", {})),
        "chem_softcaps": deepcopy(pair_summary.get("chem_softcaps", {})),
        "reference_parent": {
            "name": str(reference_parent.get("name", "exploit_parent")),
            "source": str(reference_parent.get("source", "main_pool")),
            "smiles": str(reference_parent.get("smiles", "")),
            "full_dock_combined": float(reference_parent.get("full_dock_combined", 0.0)),
            "full_dock_bottleneck": float(reference_parent.get("full_dock_bottleneck", 0.0)),
            "cheap_dock_combined": float(reference_parent.get("cheap_dock_combined", 0.0)),
            "qed": float(reference_parent.get("qed", 0.0)),
            "sa": float(reference_parent.get("sa", 0.0)),
            "lipinski": float(reference_parent.get("lipinski", 0.0)),
            "atom_count": int(reference_parent.get("atom_count", 0)),
            "mw": float(reference_parent.get("mw", 0.0)),
            "tpsa": float(reference_parent.get("tpsa", 0.0)),
            "largest_ring": float(reference_parent.get("largest_ring", 0.0)),
            "hetero_ratio": float(reference_parent.get("hetero_ratio", 0.0)),
            "weak_target": str(reference_parent.get("weak_target", "target_b")),
            "failure_tags": list(reference_parent.get("failure_tags", [])),
        },
        "memory_hits": list(memory_hits or []),
    }


def build_molecule_exploit_prompt(payload):
    return "\n".join(
        [
            "task_type: molecule_exploit",
            "",
            "You are editing one strong parent molecule into nearby exploit candidates for dual-target optimization.",
            "Generate at most two scaffold-preserving SMILES proposals for exactly one reference parent.",
            "Favor small medicinal-chemistry edits that may improve the weaker target without degrading chemistry.",
            "",
            "Rules:",
            "- choose the provided reference_parent.name",
            "- keep atom-count change small",
            "- preserve the main scaffold as much as possible",
            "- avoid obvious chemistry degradation",
            "- use edit_intent from: rescue_a, rescue_b, balanced, chem_repair",
            "",
            "Use this input JSON:",
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            "",
            "Return JSON with keys: schema_name, reference_parent_name, proposals.",
            "Each proposal must have keys: edited_smiles, edit_intent, edit_rationale_tag, notes.",
        ]
    )


def parse_molecule_exploit_response(payload, default_reference_name):
    payload = payload if isinstance(payload, dict) else {}
    proposals = []
    for item in payload.get("proposals", []):
        if not isinstance(item, dict):
            continue
        smiles = str(item.get("edited_smiles", "")).strip()
        if not smiles:
            continue
        proposals.append({
            "edited_smiles": smiles,
            "edit_intent": str(item.get("edit_intent", "balanced") or "balanced"),
            "edit_rationale_tag": str(item.get("edit_rationale_tag", "local_scaffold_edit") or "local_scaffold_edit"),
            "notes": str(item.get("notes", "")),
        })
        if len(proposals) >= 2:
            break
    return {
        "schema_name": "sman8_molecule_exploit_v1",
        "reference_parent_name": str(payload.get("reference_parent_name", default_reference_name) or default_reference_name),
        "proposals": proposals,
    }


def fallback_molecule_exploit(payload):
    reference_parent = dict(payload.get("reference_parent", {}))
    return {
        "schema_name": "sman8_molecule_exploit_v1",
        "reference_parent_name": str(reference_parent.get("name", "exploit_parent")),
        "proposals": [],
    }


def build_v9_molecule_mutation_payload(pair_summary, parent_records, memory_examples=None,
                                       max_edits_per_parent=3, max_atom_delta=3,
                                       qed_drop_tolerance=0.05, sa_drop_tolerance=0.04):
    pair_summary = dict(pair_summary or {})
    parents = []
    for parent in list(parent_records or []):
        summary = dict(parent.get("summary", {}))
        parents.append({
            "reference_parent_name": str(parent.get("name", "archive_parent")),
            "source_lane": str(parent.get("source", "archive")),
            "smiles": str(summary.get("smiles", "")),
            "metrics": {
                "vina_full_target_a": float(parent.get("raw_full_target_a", 0.0)),
                "vina_full_target_b": float(parent.get("raw_full_target_b", 0.0)),
                "vina_full_combined": float(parent.get("raw_full_combined", 0.0)),
                "vina_full_bottleneck": float(parent.get("raw_full_bottleneck", 0.0)),
                "vina_score_target_a": float(parent.get("raw_score_target_a", 0.0)),
                "vina_score_target_b": float(parent.get("raw_score_target_b", 0.0)),
                "qed": float(summary.get("qed", 0.0)),
                "sa": float(summary.get("sa", 0.0)),
                "lipinski": int(summary.get("lipinski", 0)),
            },
            "diagnosis": {
                "weak_target": str(parent.get("weak_target", "target_b")),
                "failure_tags": list(parent.get("failure_tags", [])),
            },
        })
    return {
        "schema_name": "sman8_v9_parent_pool_v1",
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "global_constraints": {
            "max_edits_per_parent": int(max_edits_per_parent),
            "max_atom_delta": int(max_atom_delta),
            "qed_drop_tolerance": float(qed_drop_tolerance),
            "sa_drop_tolerance": float(sa_drop_tolerance),
            "allowed_intents": ["rescue_a", "rescue_b", "balanced", "chem_repair"],
        },
        "memory_examples": list(memory_examples or []),
        "parents": parents,
    }


def build_v9_molecule_mutation_prompt(payload):
    memory_examples = list(payload.get("memory_examples", []))
    parts = [
        "task_type: sman8_v9_molecule_mutation",
        "",
        "You are given a set of strong parent molecules for a dual-target drug design task.",
        "",
        "Your job is to propose small edited molecules for each parent.",
        "The edits must stay close to the parent scaffold.",
        "Do not output invalid molecules.",
        "Do not make large changes.",
        "",
        "Optimization priorities:",
        "1. Improve full-docking quality for the weaker target or improve both targets together.",
        "2. Preserve or slightly improve QED and SA.",
        "3. Avoid strong chemistry regressions.",
        "4. Prefer conservative local edits.",
        "",
        "Constraints:",
        "- atom-count change <= 3",
        "- QED drop should be <= 0.05",
        "- SA drop should be <= 0.04",
        "- scaffold should remain close",
        "- at most 3 edits per parent",
        "",
    ]
    if memory_examples:
        parts.extend([
            "Few-shot accepted examples:",
            json.dumps({"memory_examples": memory_examples[:4]}, ensure_ascii=True, sort_keys=True),
            "",
        ])
    parts.extend([
        "Input JSON:",
        json.dumps(payload, ensure_ascii=True, sort_keys=True),
        "",
        'Return JSON following schema_name = "sman8_v9_molecule_mutation_response_v1".',
    ])
    return "\n".join(parts)


def build_v10_molecule_mutation_payload(pair_summary, parent_records, memory_examples=None,
                                        max_edits_per_parent=2, max_atom_delta=2):
    pair_summary = dict(pair_summary or {})
    parents = []
    for parent in list(parent_records or []):
        summary = dict(parent.get("summary", {}))
        parents.append({
            "reference_parent_name": str(parent.get("name", "archive_parent")),
            "source_lane": str(parent.get("source", "archive")),
            "smiles": str(summary.get("smiles", "")),
            "metrics": {
                "vina_full_target_a": float(parent.get("raw_full_target_a", 0.0) or 0.0),
                "vina_full_target_b": float(parent.get("raw_full_target_b", 0.0) or 0.0),
                "vina_full_combined": float(parent.get("raw_full_combined", 0.0) or 0.0),
                "vina_full_bottleneck": float(parent.get("raw_full_bottleneck", 0.0) or 0.0),
                "qed": float(summary.get("qed", 0.0)),
                "sa": float(summary.get("sa", 0.0)),
                "lipinski": int(summary.get("lipinski", 0)),
            },
            "diagnosis": {
                "weak_target": str(parent.get("weak_target", "target_b")),
                "chem_fragile": bool(parent.get("chem_fragile", False)),
                "is_archive_incumbent": bool(parent.get("is_archive_incumbent", False)),
                "last_dock_margin": float(parent.get("last_dock_margin", 0.0) or 0.0),
                "why_not_accepted_last_time": str(parent.get("why_not_accepted_last_time", "")),
                "failure_tags": list(parent.get("failure_tags", [])),
            },
        })
    return {
        "schema_name": "sman8_v10_parent_pool_v1",
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "global_constraints": {
            "max_edits_per_parent": int(max_edits_per_parent),
            "max_atom_delta": int(max_atom_delta),
            "allowed_intents": ["rescue_a", "rescue_b", "balanced", "chem_repair"],
            "allowed_site_hints": list(ALLOWED_SITE_HINTS),
            "allowed_operations": list(ALLOWED_EDIT_OPERATIONS),
        },
        "memory_examples": list(memory_examples or []),
        "parents": parents,
    }


def build_v10_1_molecule_action_payload(pair_summary, parent_records, memory_examples=None,
                                        max_actions_per_parent=2, max_atom_delta=2):
    pair_summary = dict(pair_summary or {})
    parents = []
    for parent in list(parent_records or []):
        summary = dict(parent.get("summary", {}))
        parents.append({
            "reference_parent_name": str(parent.get("name", "archive_parent")),
            "source_lane": str(parent.get("source", "archive")),
            "smiles": str(summary.get("smiles", "")),
            "metrics": {
                "vina_full_target_a": float(parent.get("raw_full_target_a", 0.0) or 0.0),
                "vina_full_target_b": float(parent.get("raw_full_target_b", 0.0) or 0.0),
                "vina_full_combined": float(parent.get("raw_full_combined", 0.0) or 0.0),
                "vina_full_bottleneck": float(parent.get("raw_full_bottleneck", 0.0) or 0.0),
                "qed": float(summary.get("qed", 0.0)),
                "sa": float(summary.get("sa", 0.0)),
                "lipinski": int(summary.get("lipinski", 0)),
            },
            "diagnosis": {
                "weak_target": str(parent.get("weak_target", "target_b")),
                "chem_fragile": bool(parent.get("chem_fragile", False)),
                "why_not_beaten_yet": str(parent.get("why_not_beaten_yet", "")),
            },
        })
    return {
        "schema_name": "sman8_v10_1_parent_pool_v1",
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "global_constraints": {
            "max_actions_per_parent": int(max_actions_per_parent),
            "max_atom_delta": int(max_atom_delta),
            "allowed_intents": ["rescue_a", "rescue_b", "balanced", "chem_repair"],
            "allowed_site_hints": list(ALLOWED_SITE_HINTS),
            "allowed_operations": list(ALLOWED_EDIT_OPERATIONS),
        },
        "memory_examples": list(memory_examples or []),
        "parents": parents,
    }


def build_v10_molecule_mutation_prompt(payload):
    memory_examples = list(payload.get("memory_examples", []))
    parts = [
        "task_type: sman8_v10_hybrid_mutation",
        "",
        "You are given a set of strong parent molecules for a dual-target drug design task.",
        "You must choose only small local edit actions.",
        "Do not output molecules.",
        "Do not output large scaffold changes.",
        "",
        "Optimization priorities:",
        "1. Improve full-docking for the weaker target or improve both targets together.",
        "2. Preserve QED and SA.",
        "3. Use chem_repair when chemistry is fragile.",
        "",
        "Strict constraints:",
        "- atom-count change <= 2",
        "- scaffold must remain close",
        "- do not introduce broad topology changes",
        "- use only the provided site hints and edit operations",
        "- at most 2 actions per parent",
        "",
    ]
    if memory_examples:
        parts.extend([
            "Accepted exploit examples:",
            json.dumps({"memory_examples": memory_examples[:3]}, ensure_ascii=True, sort_keys=True),
            "",
        ])
    parts.extend([
        "Input JSON:",
        json.dumps(payload, ensure_ascii=True, sort_keys=True),
        "",
        'Return JSON following schema_name = "sman8_v10_molecule_action_response_v1".',
    ])
    return "\n".join(parts)


def build_v10_1_molecule_action_prompt(payload):
    memory_examples = list(payload.get("memory_examples", []))
    parts = [
        "task_type: sman8_v10_1_hybrid_action",
        "",
        "You are given strong parent molecules for a dual-target drug design task.",
        "You must select only local edit actions for each parent.",
        "Do not output molecules.",
        "Use only the provided site hints and edit operations.",
        "",
        "Optimization priorities:",
        "1. Improve full-docking for the weaker target or improve both targets together.",
        "2. Preserve QED and SA.",
        "3. Prefer chem_repair when chemistry is fragile.",
        "",
        "Strict constraints:",
        "- preserve the main scaffold",
        "- avoid multi-site edits",
        "- atom-count change <= 2",
        "- at most 2 actions per parent",
        "",
    ]
    if memory_examples:
        parts.extend([
            "Accepted action examples:",
            json.dumps({"memory_examples": memory_examples[:3]}, ensure_ascii=True, sort_keys=True),
            "",
        ])
    parts.extend([
        "Input JSON:",
        json.dumps(payload, ensure_ascii=True, sort_keys=True),
        "",
        'Return JSON following schema_name = "sman8_v10_1_molecule_action_response_v1".',
    ])
    return "\n".join(parts)


def build_v10_2_action_rank_payload(pair_summary, parent_records, catalog_by_parent, memory_examples=None,
                                    max_selected_per_parent=2):
    pair_summary = dict(pair_summary or {})
    payload_parents = []
    for parent in list(parent_records or []):
        parent_name = str(parent.get("name", "archive_parent"))
        summary = dict(parent.get("summary", {}))
        catalog = []
        for item in list(catalog_by_parent.get(parent_name, [])):
            catalog.append({
                "candidate_id": str(item.get("candidate_id", "")),
                "candidate_signature": str(item.get("candidate_signature", "")),
                "site_hint": str(item.get("site_hint", "")),
                "operation": str(item.get("operation", "")),
                "edited_smiles": str(item.get("edited_smiles", "")),
                "tanimoto": float(item.get("tanimoto", 0.0) or 0.0),
                "atom_delta": int(item.get("atom_delta", 0) or 0),
                "ring_delta": int(item.get("ring_delta", 0) or 0),
                "priority": float(item.get("priority", 0.0) or 0.0),
            })
        payload_parents.append({
            "reference_parent_name": parent_name,
            "source_lane": str(parent.get("source", "archive")),
            "smiles": str(summary.get("smiles", "")),
            "weak_target": str(parent.get("weak_target", "target_b")),
            "chem_fragile": bool(parent.get("chem_fragile", False)),
            "why_not_beaten_yet": str(parent.get("why_not_beaten_yet", "")),
            "metrics": {
                "vina_full_target_a": float(parent.get("raw_full_target_a", 0.0) or 0.0),
                "vina_full_target_b": float(parent.get("raw_full_target_b", 0.0) or 0.0),
                "vina_full_bottleneck": float(parent.get("raw_full_bottleneck", 0.0) or 0.0),
                "qed": float(summary.get("qed", 0.0) or 0.0),
                "sa": float(summary.get("sa", 0.0) or 0.0),
                "lipinski": int(summary.get("lipinski", 0) or 0),
            },
            "candidate_catalog": catalog,
        })
    return {
        "schema_name": "sman8_v10_2_action_catalog_v1",
        "synergy_idx": int(pair_summary.get("synergy_idx", -1)),
        "pair_id": str(pair_summary.get("pair_id", "unknown")),
        "global_constraints": {
            "max_selected_per_parent": int(max_selected_per_parent),
            "allowed_intents": ["rescue_a", "rescue_b", "balanced", "chem_repair"],
        },
        "memory_examples": list(memory_examples or []),
        "parents": payload_parents,
    }


def build_v10_2_action_rank_prompt(payload):
    memory_examples = list(payload.get("memory_examples", []))
    parts = [
        "task_type: sman8_v10_2_action_rank",
        "",
        "You are given strong parent molecules and a legal candidate action catalog for each parent.",
        "You must only select candidate IDs from each provided catalog.",
        "Do not output molecules.",
        "Do not invent new candidates.",
        "",
        "Optimization priorities:",
        "1. Improve full-docking for the weaker target or improve both targets together.",
        "2. Preserve QED and SA.",
        "3. Prefer chem_repair when chemistry is fragile.",
        "",
    ]
    if memory_examples:
        parts.extend([
            "Accepted action examples:",
            json.dumps({"memory_examples": memory_examples[:3]}, ensure_ascii=True, sort_keys=True),
            "",
        ])
    parts.extend([
        "Input JSON:",
        json.dumps(payload, ensure_ascii=True, sort_keys=True),
        "",
        'Return JSON following schema_name = "sman8_v10_2_action_rank_response_v1".',
    ])
    return "\n".join(parts)


def parse_v9_molecule_mutation_response(payload, default_parent_names):
    payload = payload if isinstance(payload, dict) else {}
    allowed_intents = {"rescue_a", "rescue_b", "balanced", "chem_repair"}
    allowed_tags = {
        "scaffold_local_substitution",
        "hetero_rebalance",
        "ring_softening",
        "polarity_repair",
        "hydrophobe_repair",
    }
    default_parent_names = [str(name) for name in (default_parent_names or [])]
    responses = []
    seen = set()
    for item in payload.get("responses", []):
        if not isinstance(item, dict):
            continue
        parent_name = str(item.get("reference_parent_name", "")).strip()
        if not parent_name or parent_name not in default_parent_names or parent_name in seen:
            continue
        edits = []
        for edit in item.get("edits", []):
            if not isinstance(edit, dict):
                continue
            smiles = str(edit.get("edited_smiles", "")).strip()
            if not smiles:
                continue
            intent = str(edit.get("edit_intent", "balanced") or "balanced")
            if intent not in allowed_intents:
                intent = "balanced"
            tag = str(edit.get("edit_rationale_tag", "scaffold_local_substitution") or "scaffold_local_substitution")
            if tag not in allowed_tags:
                tag = "scaffold_local_substitution"
            expected_effects = [str(effect) for effect in list(edit.get("expected_effects", []))[:4]]
            edits.append({
                "edited_smiles": smiles,
                "edit_intent": intent,
                "edit_rationale_tag": tag,
                "expected_effects": expected_effects,
            })
            if len(edits) >= 3:
                break
        responses.append({
            "reference_parent_name": parent_name,
            "edits": edits,
        })
        seen.add(parent_name)
    return {
        "schema_name": "sman8_v9_molecule_mutation_response_v1",
        "responses": responses,
    }


def parse_v10_molecule_mutation_response(payload, default_parent_names):
    payload = payload if isinstance(payload, dict) else {}
    allowed_intents = {"rescue_a", "rescue_b", "balanced", "chem_repair"}
    allowed_site_hints = set(ALLOWED_SITE_HINTS)
    allowed_ops = set(ALLOWED_EDIT_OPERATIONS)
    allowed_confidence = {"high", "medium"}
    default_parent_names = [str(name) for name in (default_parent_names or [])]
    responses = []
    seen = set()
    for item in payload.get("responses", []):
        if not isinstance(item, dict):
            continue
        parent_name = str(item.get("reference_parent_name", "")).strip()
        if not parent_name or parent_name not in default_parent_names or parent_name in seen:
            continue
        edits = []
        for edit in item.get("edits", []):
            if not isinstance(edit, dict):
                continue
            site_hint = str(edit.get("edit_site_hint", "")).strip()
            operation = str(edit.get("edit_operation", "")).strip()
            if site_hint not in allowed_site_hints or operation not in allowed_ops:
                continue
            intent = str(edit.get("edit_intent", "balanced") or "balanced")
            if intent not in allowed_intents:
                intent = "balanced"
            confidence = str(edit.get("confidence", "medium") or "medium")
            if confidence not in allowed_confidence:
                confidence = "medium"
            edits.append({
                "edit_site_hint": site_hint,
                "edit_operation": operation,
                "edit_intent": intent,
                "confidence": confidence,
            })
            if len(edits) >= 2:
                break
        responses.append({
            "reference_parent_name": parent_name,
            "edits": edits,
        })
        seen.add(parent_name)
    return {
        "schema_name": "sman8_v10_molecule_action_response_v1",
        "responses": responses,
    }


def parse_v10_1_molecule_action_response(payload, default_parent_names):
    payload = payload if isinstance(payload, dict) else {}
    allowed_intents = {"rescue_a", "rescue_b", "balanced", "chem_repair"}
    allowed_site_hints = set(ALLOWED_SITE_HINTS)
    allowed_ops = set(ALLOWED_EDIT_OPERATIONS)
    allowed_confidence = {"high", "medium"}
    default_parent_names = [str(name) for name in (default_parent_names or [])]
    responses = []
    seen = set()
    for item in payload.get("responses", []):
        if not isinstance(item, dict):
            continue
        parent_name = str(item.get("reference_parent_name", "")).strip()
        if not parent_name or parent_name not in default_parent_names or parent_name in seen:
            continue
        edits = []
        for edit in item.get("edits", []):
            if not isinstance(edit, dict):
                continue
            site_hint = str(edit.get("edit_site_hint", "")).strip()
            operation = str(edit.get("edit_operation", "")).strip()
            if site_hint not in allowed_site_hints or operation not in allowed_ops:
                continue
            intent = str(edit.get("edit_intent", "balanced") or "balanced")
            if intent not in allowed_intents:
                intent = "balanced"
            confidence = str(edit.get("confidence", "medium") or "medium")
            if confidence not in allowed_confidence:
                confidence = "medium"
            edits.append({
                "edit_site_hint": site_hint,
                "edit_operation": operation,
                "edit_intent": intent,
                "confidence": confidence,
            })
            if len(edits) >= 2:
                break
        responses.append({
            "reference_parent_name": parent_name,
            "edits": edits,
        })
        seen.add(parent_name)
    return {
        "schema_name": "sman8_v10_1_molecule_action_response_v1",
        "responses": responses,
    }


def parse_v10_2_action_rank_response(payload, default_parent_names, catalog_ids_by_parent):
    payload = payload if isinstance(payload, dict) else {}
    allowed_intents = {"rescue_a", "rescue_b", "balanced", "chem_repair"}
    allowed_confidence = {"high", "medium"}
    default_parent_names = [str(name) for name in (default_parent_names or [])]
    responses = []
    seen = set()
    for item in payload.get("responses", []):
        if not isinstance(item, dict):
            continue
        parent_name = str(item.get("reference_parent_name", "")).strip()
        if not parent_name or parent_name not in default_parent_names or parent_name in seen:
            continue
        allowed_ids = set(str(x) for x in list(catalog_ids_by_parent.get(parent_name, [])))
        selected_candidate_ids = []
        for candidate_id in list(item.get("selected_candidate_ids", [])):
            candidate_id = str(candidate_id).strip()
            if candidate_id in allowed_ids and candidate_id not in selected_candidate_ids:
                selected_candidate_ids.append(candidate_id)
            if len(selected_candidate_ids) >= 2:
                break
        intent = str(item.get("edit_intent", "balanced") or "balanced")
        if intent not in allowed_intents:
            intent = "balanced"
        confidence = str(item.get("confidence", "medium") or "medium")
        if confidence not in allowed_confidence:
            confidence = "medium"
        responses.append({
            "reference_parent_name": parent_name,
            "selected_candidate_ids": selected_candidate_ids,
            "edit_intent": intent,
            "confidence": confidence,
        })
        seen.add(parent_name)
    return {
        "schema_name": "sman8_v10_2_action_rank_response_v1",
        "responses": responses,
    }


def fallback_v9_molecule_mutation(payload):
    responses = []
    for parent in list(payload.get("parents", [])):
        parent_name = str(parent.get("reference_parent_name", "")).strip()
        if not parent_name:
            continue
        responses.append({
            "reference_parent_name": parent_name,
            "edits": [],
        })
    return {
        "schema_name": "sman8_v9_molecule_mutation_response_v1",
        "responses": responses,
    }


def fallback_v10_molecule_mutation(payload):
    responses = []
    for parent in list(payload.get("parents", [])):
        parent_name = str(parent.get("reference_parent_name", "")).strip()
        if not parent_name:
            continue
        responses.append({
            "reference_parent_name": parent_name,
            "edits": [],
        })
    return {
        "schema_name": "sman8_v10_molecule_action_response_v1",
        "responses": responses,
    }


def fallback_v10_1_molecule_action(payload):
    responses = []
    for parent in list(payload.get("parents", [])):
        parent_name = str(parent.get("reference_parent_name", "")).strip()
        if not parent_name:
            continue
        responses.append({
            "reference_parent_name": parent_name,
            "edits": [],
        })
    return {
        "schema_name": "sman8_v10_1_molecule_action_response_v1",
        "responses": responses,
    }


def fallback_v10_2_action_rank(payload):
    responses = []
    for parent in list(payload.get("parents", [])):
        parent_name = str(parent.get("reference_parent_name", "")).strip()
        if not parent_name:
            continue
        responses.append({
            "reference_parent_name": parent_name,
            "selected_candidate_ids": [],
            "edit_intent": "balanced",
            "confidence": "medium",
        })
    return {
        "schema_name": "sman8_v10_2_action_rank_response_v1",
        "responses": responses,
    }


def build_exploit_edit_prompt(payload):
    return "\n".join(
        [
            "task_type: exploit_edit",
            "",
            "You are reviewing strong parent control programs and a memory of prior successful edits.",
            "You must propose a local exploit edit around one provided reference_program_name only.",
            "Use chemistry repair when needed.",
            "",
            "Allowed directives:",
            ", ".join(ALLOWED_EDIT_DIRECTIVES),
            "",
            "Rules:",
            "- choose one reference_program_name from top_programs",
            "- return primary_directive and optionally secondary_directive",
            "- optionally return repair_directive",
            "- use target_intent from: rescue_a, rescue_b, balanced, chem_repair",
            "- use risk_level from: low, mid",
            "",
            "Use this input JSON:",
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            "",
            "Return JSON with keys: schema_name, reference_program_name, weak_target, primary_directive, secondary_directive, repair_directive, target_intent, risk_level, notes.",
        ]
    )


def call_exploit_edit(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_exploit_edit(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_teacher_edit(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_teacher_edit(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_molecule_exploit(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_molecule_exploit(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_v9_molecule_mutation(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_v9_molecule_mutation(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_v10_molecule_mutation(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_v10_molecule_mutation(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_v10_1_molecule_action(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_v10_1_molecule_action(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_v10_2_action_rank(edit_payload, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = fallback_v10_2_action_rank(edit_payload)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def directive_fields(directive):
    return list(DIRECTIVE_FIELD_MAP.get(directive, []))


def directive_freeze_fields(directives, extra_freeze=None):
    freeze_fields = []
    for directive in directives:
        if directive == "freeze_anchor":
            for field in ANCHOR_FIELDS:
                if field not in freeze_fields:
                    freeze_fields.append(field)
        elif directive == "freeze_conflict":
            for field in CONFLICT_FIELDS:
                if field not in freeze_fields:
                    freeze_fields.append(field)
    for field in extra_freeze or []:
        if field in PROGRAM_FIELD_NAMES and field not in freeze_fields:
            freeze_fields.append(field)
    return freeze_fields


def default_mutation_scale_for_fields(fields):
    scales = {}
    for field in fields:
        if field == "start_t":
            scales[field] = 6.0
        elif field in ("prior_blend", "temporal_noise_scale", "temporal_noise_clip"):
            scales[field] = 0.004
        elif "late" in field:
            scales[field] = 0.025
        elif "mid" in field:
            scales[field] = 0.045
        elif "early" in field:
            scales[field] = 0.060
        else:
            scales[field] = 0.040
    return scales


def _apply_delta(program, field, delta, bounds):
    current = float(program.get(field, 0.0))
    field_bounds = bounds[field]
    updated = current + delta
    if field == "start_t":
        program[field] = int(round(_clip(updated, field_bounds["min"], field_bounds["max"])))
    else:
        program[field] = float(_clip(updated, field_bounds["min"], field_bounds["max"]))


def _clamp_program(program, bounds):
    normalized = deepcopy(program)
    for field in PROGRAM_FIELD_NAMES:
        if field not in normalized:
            continue
        value = float(normalized[field])
        if field == "start_t":
            normalized[field] = int(round(_clip(value, bounds[field]["min"], bounds[field]["max"])))
        else:
            normalized[field] = float(_clip(value, bounds[field]["min"], bounds[field]["max"]))
    normalized["temporal_noise_enabled"] = True
    return normalized


def apply_edit_directive(program, directive, magnitude_level, bounds, weak_target="target_b"):
    magnitude = "medium" if str(magnitude_level).lower() == "medium" else "small"
    p = _clamp_program(deepcopy(program), bounds)
    if directive in ("freeze_anchor", "freeze_conflict"):
        return p

    def choose(small, medium):
        return medium if magnitude == "medium" else small

    if directive == "increase_conflict_mid":
        _apply_delta(p, "temporal_noise_mid", choose(0.03, 0.06), bounds)
        _apply_delta(p, "temporal_noise_conflict_mid", choose(0.04, 0.08), bounds)
        _apply_delta(p, "temporal_noise_conflict_gain", choose(0.02, 0.04), bounds)
    elif directive == "increase_conflict_late":
        _apply_delta(p, "temporal_noise_late", choose(0.01, 0.02), bounds)
        _apply_delta(p, "temporal_noise_conflict_late", choose(0.02, 0.05), bounds)
        _apply_delta(p, "temporal_noise_conflict_gain", choose(0.02, 0.03), bounds)
    elif directive == "decrease_late_noise":
        _apply_delta(p, "temporal_noise_late", -choose(0.02, 0.04), bounds)
        _apply_delta(p, "temporal_noise_clip", -choose(0.01, 0.02), bounds)
    elif directive == "decrease_global_scale":
        _apply_delta(p, "temporal_noise_scale", -choose(0.003, 0.006), bounds)
    elif directive == "increase_start_t":
        _apply_delta(p, "start_t", choose(6.0, 10.0), bounds)
    elif directive == "increase_anchor_early":
        _apply_delta(p, "temporal_noise_anchor_weight", choose(0.04, 0.08), bounds)
        _apply_delta(p, "temporal_noise_anchor_early", choose(0.06, 0.12), bounds)
    elif directive == "decrease_prior_blend":
        _apply_delta(p, "prior_blend", -choose(0.015, 0.03), bounds)
    elif directive == "increase_prior_blend":
        _apply_delta(p, "prior_blend", choose(0.015, 0.03), bounds)
    elif directive == "preserve_chem_safe":
        _apply_delta(p, "prior_blend", choose(0.010, 0.020), bounds)
        _apply_delta(p, "temporal_noise_scale", -choose(0.002, 0.004), bounds)
        _apply_delta(p, "temporal_noise_late", -choose(0.01, 0.02), bounds)
        _apply_delta(p, "temporal_noise_clip", -choose(0.01, 0.02), bounds)
    elif directive == "repair_chem_after_dock":
        _apply_delta(p, "prior_blend", choose(0.008, 0.016), bounds)
        _apply_delta(p, "temporal_noise_scale", -choose(0.002, 0.004), bounds)
        _apply_delta(p, "temporal_noise_late", -choose(0.01, 0.02), bounds)
        _apply_delta(p, "temporal_noise_clip", -choose(0.01, 0.02), bounds)
        _apply_delta(p, "temporal_noise_anchor_weight", choose(0.02, 0.05), bounds)
    elif directive == "rebalance_after_dock":
        if weak_target == "target_b":
            _apply_delta(p, "temporal_noise_conflict_mid", choose(0.02, 0.05), bounds)
            _apply_delta(p, "temporal_noise_conflict_late", choose(0.01, 0.02), bounds)
            _apply_delta(p, "temporal_noise_late", -choose(0.005, 0.015), bounds)
        else:
            _apply_delta(p, "temporal_noise_anchor_early", choose(0.03, 0.07), bounds)
            _apply_delta(p, "temporal_noise_conflict_early", choose(0.02, 0.05), bounds)
            _apply_delta(p, "prior_blend", choose(0.006, 0.012), bounds)
    elif directive == "rescue_weaker_target":
        if weak_target == "target_b":
            _apply_delta(p, "start_t", choose(4.0, 8.0), bounds)
            _apply_delta(p, "temporal_noise_conflict_mid", choose(0.03, 0.06), bounds)
            _apply_delta(p, "temporal_noise_conflict_late", choose(0.01, 0.03), bounds)
            _apply_delta(p, "temporal_noise_late", -choose(0.01, 0.02), bounds)
        else:
            _apply_delta(p, "temporal_noise_early", choose(0.05, 0.10), bounds)
            _apply_delta(p, "temporal_noise_conflict_early", choose(0.03, 0.06), bounds)
            _apply_delta(p, "temporal_noise_anchor_early", choose(0.05, 0.10), bounds)
            _apply_delta(p, "prior_blend", choose(0.01, 0.02), bounds)
    return _clamp_program(p, bounds)


def filter_local_edit_candidate(reference_program, child_program, reference_code, child_code, l2_threshold=1.25):
    reasons = []
    if reference_code is not None and child_code is not None:
        l2 = float(np.linalg.norm(np.asarray(child_code, dtype=np.float64) - np.asarray(reference_code, dtype=np.float64)))
        if l2 > float(l2_threshold):
            reasons.append(f"latent_l2>{l2_threshold:.2f}:{l2:.4f}")
    for field, limit in PROXIMITY_LIMITS.items():
        if field not in reference_program or field not in child_program:
            continue
        delta = abs(float(child_program[field]) - float(reference_program[field]))
        if delta > float(limit):
            reasons.append(f"{field}>{limit}:{delta:.4f}")
    return len(reasons) == 0, reasons
