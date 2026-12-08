from copy import deepcopy


ALLOWED_INTENTS = {"balanced", "rescue_a", "rescue_b", "chem_safe", "diversity"}
ALLOWED_FAILURE_RULES = {
    "if_valid_ratio_low_reduce_scale",
    "if_valid_ratio_low_reduce_late_noise",
    "if_gap_high_increase_conflict_mid",
    "if_gap_high_increase_start_t",
    "if_qed_low_reduce_late_noise",
    "if_qed_low_reduce_scale",
    "if_chem_safe_good_expand_mid_conflict",
    "if_target_a_weak_shift_to_rescue_a",
    "if_target_b_weak_shift_to_rescue_b",
    "increase_temporal_noise_conflict_mid",
    "increase_temporal_noise_conflict_late",
    "increase_start_t",
    "decrease_temporal_noise_scale",
    "decrease_temporal_noise_late",
    "decrease_prior_blend",
    "increase_prior_blend",
    "freeze_anchor_fields",
    "freeze_conflict_fields",
}
PROGRAM_FIELD_NAMES = [
    "start_t",
    "prior_blend",
    "temporal_noise_scale",
    "temporal_noise_early",
    "temporal_noise_mid",
    "temporal_noise_late",
    "temporal_noise_anchor_weight",
    "temporal_noise_anchor_early",
    "temporal_noise_anchor_mid",
    "temporal_noise_anchor_late",
    "temporal_noise_conflict_early",
    "temporal_noise_conflict_mid",
    "temporal_noise_conflict_late",
    "temporal_noise_conflict_gain",
    "temporal_noise_conflict_floor",
    "temporal_noise_clip",
]


def _clip(value, low, high):
    return max(low, min(high, value))


def _normalize_share(shares):
    total = sum(max(0.0, float(x)) for x in shares)
    if total <= 1e-8:
        return [1.0 / len(shares) for _ in shares]
    return [max(0.0, float(x)) / total for x in shares]


def normalize_program(raw_program, base_program, global_bounds, bounds_overrides=None):
    program = deepcopy(base_program)
    bounds_overrides = bounds_overrides or {}
    for key in PROGRAM_FIELD_NAMES:
        if key in raw_program:
            program[key] = raw_program[key]
    for key in PROGRAM_FIELD_NAMES:
        bounds = deepcopy(global_bounds[key])
        if key in bounds_overrides:
            bounds["min"] = max(bounds["min"], bounds_overrides[key].get("min", bounds["min"]))
            bounds["max"] = min(bounds["max"], bounds_overrides[key].get("max", bounds["max"]))
            if bounds["max"] < bounds["min"]:
                bounds["max"] = bounds["min"]
        if program.get(key) is None:
            continue
        value = float(program[key])
        if key == "start_t":
            program[key] = int(round(_clip(value, bounds["min"], bounds["max"])))
        else:
            program[key] = float(_clip(value, bounds["min"], bounds["max"]))
    program["temporal_noise_enabled"] = True
    return program


def normalize_bounds_overrides(raw_bounds, global_bounds):
    raw_bounds = raw_bounds or {}
    normalized = {}
    for key, bounds in raw_bounds.items():
        if key not in global_bounds or not isinstance(bounds, dict):
            continue
        low = bounds.get("min", global_bounds[key]["min"])
        high = bounds.get("max", global_bounds[key]["max"])
        low = max(global_bounds[key]["min"], float(low))
        high = min(global_bounds[key]["max"], float(high))
        if high < low:
            high = low
        normalized[key] = {"min": low, "max": high}
    return normalized


def normalize_active_dims(raw_dims):
    if not raw_dims:
        return []
    result = []
    for item in raw_dims:
        if item in PROGRAM_FIELD_NAMES and item not in result:
            result.append(item)
    return result


def normalize_mutation_scale_overrides(raw_scales, active_dims):
    raw_scales = raw_scales or {}
    normalized = {}
    for key in active_dims:
        if key in raw_scales:
            normalized[key] = max(1e-6, float(raw_scales[key]))
    return normalized


def default_family_templates(pair_summary):
    base = deepcopy(pair_summary["base_seed_program"])
    bounds = pair_summary["bounds"]
    weak_target = pair_summary.get("weak_target_default", "target_b")
    families = [
        {
            "family_id": "balanced_conflict_mid",
            "intent": "balanced",
            "budget_share": 0.32,
            "seed_program": normalize_program(
                {
                    "start_t": base["start_t"] + 2,
                    "prior_blend": base["prior_blend"] + 0.01,
                    "temporal_noise_mid": base["temporal_noise_mid"] + 0.08,
                    "temporal_noise_conflict_mid": base["temporal_noise_conflict_mid"] + 0.04,
                },
                base,
                bounds,
            ),
            "active_dims": [
                "start_t",
                "prior_blend",
                "temporal_noise_scale",
                "temporal_noise_mid",
                "temporal_noise_conflict_mid",
                "temporal_noise_conflict_gain",
            ],
            "mutation_scale_overrides": {
                "start_t": 8.0,
                "prior_blend": 0.015,
                "temporal_noise_scale": 0.005,
                "temporal_noise_mid": 0.08,
                "temporal_noise_conflict_mid": 0.07,
                "temporal_noise_conflict_gain": 0.04,
            },
            "bounds_overrides": {
                "start_t": {"min": base["start_t"] - 10, "max": base["start_t"] + 15},
                "prior_blend": {"min": 0.08, "max": 0.13},
                "temporal_noise_mid": {"min": max(bounds["temporal_noise_mid"]["min"], 0.22), "max": 0.55},
            },
            "failure_rules": [
                "if_valid_ratio_low_reduce_scale",
                "if_gap_high_increase_conflict_mid",
                "if_qed_low_reduce_late_noise",
            ],
        },
        {
            "family_id": "rescue_a_late",
            "intent": "rescue_a",
            "budget_share": 0.24,
            "seed_program": normalize_program(
                {
                    "start_t": base["start_t"] + 6,
                    "temporal_noise_late": base["temporal_noise_late"] + 0.03,
                    "temporal_noise_conflict_late": min(bounds["temporal_noise_conflict_late"]["max"], base["temporal_noise_conflict_late"] + 0.02),
                    "temporal_noise_scale": max(bounds["temporal_noise_scale"]["min"], base["temporal_noise_scale"] - 0.002),
                },
                base,
                bounds,
            ),
            "active_dims": ["start_t", "temporal_noise_late", "temporal_noise_conflict_late", "temporal_noise_scale"],
            "mutation_scale_overrides": {
                "start_t": 8.0,
                "temporal_noise_late": 0.03,
                "temporal_noise_conflict_late": 0.03,
                "temporal_noise_scale": 0.004,
            },
            "bounds_overrides": {},
            "failure_rules": ["if_target_a_weak_shift_to_rescue_a", "decrease_temporal_noise_scale"],
        },
        {
            "family_id": "rescue_b_late",
            "intent": "rescue_b",
            "budget_share": 0.24 if weak_target == "target_b" else 0.18,
            "seed_program": normalize_program(
                {
                    "start_t": base["start_t"] + 5,
                    "temporal_noise_late": base["temporal_noise_late"] + 0.04,
                    "temporal_noise_conflict_mid": base["temporal_noise_conflict_mid"] + 0.03,
                    "temporal_noise_scale": max(bounds["temporal_noise_scale"]["min"], base["temporal_noise_scale"] - 0.001),
                },
                base,
                bounds,
            ),
            "active_dims": ["start_t", "temporal_noise_mid", "temporal_noise_late", "temporal_noise_conflict_mid", "temporal_noise_scale"],
            "mutation_scale_overrides": {
                "start_t": 8.0,
                "temporal_noise_mid": 0.07,
                "temporal_noise_late": 0.03,
                "temporal_noise_conflict_mid": 0.05,
                "temporal_noise_scale": 0.004,
            },
            "bounds_overrides": {},
            "failure_rules": ["if_target_b_weak_shift_to_rescue_b", "decrease_temporal_noise_scale"],
        },
        {
            "family_id": "chem_safe_low_noise",
            "intent": "chem_safe",
            "budget_share": 0.20,
            "seed_program": normalize_program(
                {
                    "prior_blend": min(bounds["prior_blend"]["max"], base["prior_blend"] + 0.015),
                    "temporal_noise_scale": max(bounds["temporal_noise_scale"]["min"], base["temporal_noise_scale"] - 0.008),
                    "temporal_noise_late": max(bounds["temporal_noise_late"]["min"], base["temporal_noise_late"] - 0.01),
                    "temporal_noise_clip": max(bounds["temporal_noise_clip"]["min"], base["temporal_noise_clip"] - 0.02),
                },
                base,
                bounds,
            ),
            "active_dims": ["prior_blend", "temporal_noise_scale", "temporal_noise_late", "temporal_noise_clip"],
            "mutation_scale_overrides": {
                "prior_blend": 0.012,
                "temporal_noise_scale": 0.003,
                "temporal_noise_late": 0.02,
                "temporal_noise_clip": 0.01,
            },
            "bounds_overrides": {
                "temporal_noise_scale": {"min": bounds["temporal_noise_scale"]["min"], "max": min(bounds["temporal_noise_scale"]["max"], 0.04)},
                "temporal_noise_late": {"min": bounds["temporal_noise_late"]["min"], "max": min(bounds["temporal_noise_late"]["max"], 0.08)},
            },
            "failure_rules": ["if_valid_ratio_low_reduce_scale", "if_qed_low_reduce_late_noise"],
        },
    ]
    return families


def parse_family_prior_response(payload, pair_summary):
    defaults = default_family_templates(pair_summary)
    raw_families = payload.get("families") if isinstance(payload, dict) else None
    if not isinstance(raw_families, list) or not raw_families:
        raw_families = defaults
    normalized = []
    shares = []
    used_intents = set()
    for idx, fallback in enumerate(defaults):
        raw = raw_families[idx] if idx < len(raw_families) and isinstance(raw_families[idx], dict) else {}
        intent = raw.get("intent", fallback["intent"])
        if intent not in ALLOWED_INTENTS:
            intent = fallback["intent"]
        family = {
            "family_id": str(raw.get("family_id", fallback["family_id"])),
            "intent": intent,
        }
        bounds_overrides = normalize_bounds_overrides(raw.get("bounds_overrides"), pair_summary["bounds"])
        family["seed_program"] = normalize_program(
            raw.get("seed_program", {}),
            fallback["seed_program"],
            pair_summary["bounds"],
            bounds_overrides=bounds_overrides,
        )
        family["active_dims"] = normalize_active_dims(raw.get("active_dims", fallback["active_dims"]))
        if not family["active_dims"]:
            family["active_dims"] = list(fallback["active_dims"])
        family["mutation_scale_overrides"] = normalize_mutation_scale_overrides(
            raw.get("mutation_scale_overrides", fallback["mutation_scale_overrides"]),
            family["active_dims"],
        )
        if not family["mutation_scale_overrides"]:
            family["mutation_scale_overrides"] = deepcopy(fallback["mutation_scale_overrides"])
        family["bounds_overrides"] = bounds_overrides or deepcopy(fallback["bounds_overrides"])
        rules = raw.get("failure_rules", fallback["failure_rules"])
        family["failure_rules"] = [rule for rule in rules if rule in ALLOWED_FAILURE_RULES]
        share = float(raw.get("budget_share", fallback["budget_share"]))
        shares.append(share)
        normalized.append(family)
        used_intents.add(intent)
    normalized_shares = _normalize_share(shares[: len(normalized)])
    for family, share in zip(normalized, normalized_shares):
        family["budget_share"] = float(share)
    global_policy = payload.get("global_policy", {}) if isinstance(payload, dict) else {}
    return {
        "schema_name": "sman7_llm_family_prior_v1",
        "global_policy": {
            "recommended_search_emphasis": str(global_policy.get("recommended_search_emphasis", "balanced_bottleneck")),
            "enable_sparse_docking_probe": bool(global_policy.get("enable_sparse_docking_probe", False)),
            "sparse_docking_probe_top_families": int(global_policy.get("sparse_docking_probe_top_families", 2)),
            "sparse_docking_probe_top_programs_per_family": int(global_policy.get("sparse_docking_probe_top_programs_per_family", 1)),
            "must_keep_diversity_family_ids": list(global_policy.get("must_keep_diversity_family_ids", ["chem_safe_low_noise"])),
            "notes": str(global_policy.get("notes", "")),
        },
        "families": normalized,
    }


def parse_gen0_critic_response(payload, family_ids):
    payload = payload if isinstance(payload, dict) else {}
    budget_update = payload.get("family_budget_update", [])
    shares = []
    share_lookup = {}
    for item in budget_update:
        if not isinstance(item, dict):
            continue
        family_id = str(item.get("family_id", ""))
        if family_id not in family_ids:
            continue
        share_lookup[family_id] = float(item.get("new_budget_share", 0.0))
    for family_id in family_ids:
        shares.append(share_lookup.get(family_id, 1.0))
    normalized = _normalize_share(shares)
    normalized_budget_update = [
        {"family_id": family_id, "new_budget_share": float(share)}
        for family_id, share in zip(family_ids, normalized)
    ]
    mutation_directives = []
    for item in payload.get("mutation_directives", []):
        if not isinstance(item, dict):
            continue
        family_id = str(item.get("family_id", ""))
        if family_id not in family_ids:
            continue
        mutation_directives.append(
            {
                "family_id": family_id,
                "increase": normalize_active_dims(item.get("increase", [])),
                "decrease": normalize_active_dims(item.get("decrease", [])),
                "freeze": normalize_active_dims(item.get("freeze", [])),
            }
        )
    return {
        "schema_name": "sman7_llm_gen0_critic_v1",
        "weak_target": str(payload.get("weak_target", "target_b")),
        "family_budget_update": normalized_budget_update,
        "preserve_family_ids": [family_id for family_id in payload.get("preserve_family_ids", []) if family_id in family_ids],
        "drop_family_ids": [family_id for family_id in payload.get("drop_family_ids", []) if family_id in family_ids],
        "spawn_variants": [item for item in payload.get("spawn_variants", []) if isinstance(item, dict)],
        "mutation_directives": mutation_directives,
        "enable_sparse_docking_probe": bool(payload.get("enable_sparse_docking_probe", False)),
        "notes": str(payload.get("notes", "")),
    }
