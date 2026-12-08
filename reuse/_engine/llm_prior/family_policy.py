from copy import deepcopy
import json

from .prompts import SYSTEM_PROMPT, build_family_prior_prompt, build_gen0_critic_prompt
from .schemas import PROGRAM_FIELD_NAMES, parse_family_prior_response, parse_gen0_critic_response


LATENT_DIM_FIELD_MAP = {
    "start_t": [0],
    "prior_blend": [1],
    "temporal_noise_scale": [2],
    "temporal_noise_early": [3],
    "temporal_noise_mid": [4],
    "temporal_noise_late": [5],
    "temporal_noise_anchor_weight": [6],
    "temporal_noise_anchor_early": [6, 7],
    "temporal_noise_anchor_mid": [6, 7],
    "temporal_noise_anchor_late": [6, 7],
    "temporal_noise_conflict_early": [8, 9],
    "temporal_noise_conflict_mid": [8, 9],
    "temporal_noise_conflict_late": [8, 9],
    "temporal_noise_conflict_gain": [8, 9],
    "temporal_noise_conflict_floor": [8, 9],
    "temporal_noise_clip": [2],
}


def family_fields_to_latent_dims(fields):
    dims = []
    for field in fields:
        dims.extend(LATENT_DIM_FIELD_MAP.get(field, []))
    ordered = []
    for dim in dims:
        if dim not in ordered:
            ordered.append(dim)
    return ordered


def build_pair_summary(args, pair_id, synergy_idx, reference_stats, target_atom_count, base_seed_program, bounds, weak_target_default="target_b"):
    reference_stats = reference_stats or {}
    return {
        "schema_name": "sman7_pair_summary_v1",
        "pair_id": str(pair_id),
        "synergy_idx": int(synergy_idx),
        "targets": {"target_a": "target_a", "target_b": "target_b"},
        "search_context": {
            "anchor_start_t": int(args.anchor_start_t),
            "base_num_steps": int(args.num_steps or 100),
            "candidate_multiplier": int(args.candidate_multiplier),
            "latent_search_population": int(args.latent_search_population),
            "latent_search_generations": int(args.latent_search_generations),
            "latent_search_eval_samples": int(args.latent_search_eval_samples),
            "final_proposals": int(args.num_samples * args.candidate_multiplier),
        },
        "reference_profile": {
            "profile": str(getattr(args, "_reference_profile", "balanced")),
            "anchor_atoms": int(getattr(args, "_anchor_atom_count", target_atom_count or 0) or 0),
            "sampled_prior_atoms": int(target_atom_count or 0),
            "atom_median": int(reference_stats.get("atom_median", target_atom_count or 0)),
            "atom_p25": int(reference_stats.get("atom_p25", target_atom_count or 0)),
            "atom_p75": int(reference_stats.get("atom_p75", target_atom_count or 0)),
            "mw_p75": float(reference_stats.get("mw_p75", 0.0)),
            "tpsa_p75": float(reference_stats.get("tpsa_p75", 0.0)),
            "largest_ring_p75": float(reference_stats.get("largest_ring_p75", 0.0)),
            "hetero_ratio_mean": float(reference_stats.get("hetero_ratio_mean", 0.0)),
        },
        "chem_softcaps": {
            "mw_softcap": float(args.chem_mw_softcap),
            "tpsa_softcap": float(args.chem_tpsa_softcap),
            "logp_softcap": float(args.chem_logp_softcap),
            "largest_ring_softcap": float(args.chem_largest_ring_softcap),
            "qed_floor": float(args.chem_qed_floor),
            "sa_floor": float(args.chem_sa_floor),
        },
        "bounds": deepcopy(bounds),
        "base_seed_program": deepcopy(base_seed_program),
        "weak_target_default": weak_target_default,
    }


def _fallback_family_prior(pair_summary):
    return parse_family_prior_response({}, pair_summary)


def call_family_prior(pair_summary, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = _fallback_family_prior(pair_summary)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def call_gen0_critic(review_payload, family_ids, logger=None, model=None, timeout=180, max_retries=2, retry_backoff=2.0):
    fallback = parse_gen0_critic_response({}, family_ids)
    return ({'error': 'local_rules'}, fallback, 'local_rules')


def build_initial_family_population(args, rng, encode_program_to_latent, family_prior, base_seed_program=None):
    population = []
    families = family_prior.get("families", [])
    for family in families:
        population.append(
            {
                "code": encode_program_to_latent(family["seed_program"], args, dim=max(10, int(args.latent_search_dim))),
                "name": f"family_seed_{family['family_id']}",
                "origin": family["family_id"],
                "family_id": family["family_id"],
                "intent": family["intent"],
                "budget_share": float(family["budget_share"]),
                "active_dims": list(family["active_dims"]),
                "mutation_scale_overrides": deepcopy(family["mutation_scale_overrides"]),
                "bounds_overrides": deepcopy(family["bounds_overrides"]),
                "failure_rules": list(family["failure_rules"]),
            }
        )
    if families:
        base_family = families[0]
        base_program = deepcopy(base_seed_program) if base_seed_program is not None else deepcopy(base_family["seed_program"])
        population.insert(
            0,
            {
                "code": encode_program_to_latent(base_program, args, dim=max(10, int(args.latent_search_dim))),
                "name": "baseline_refprior_seed",
                "origin": "base_seed",
                "family_id": "base_seed",
                "intent": "balanced",
                "budget_share": 0.0,
                "active_dims": list(base_family["active_dims"]),
                "mutation_scale_overrides": deepcopy(base_family["mutation_scale_overrides"]),
                "bounds_overrides": deepcopy(base_family["bounds_overrides"]),
                "failure_rules": list(base_family["failure_rules"]),
            },
        )
    return population


def apply_family_constraints_to_program(program, family, global_bounds):
    if family is None:
        return program
    constrained = deepcopy(program)
    constrained["family_id"] = family.get("family_id", "unknown")
    constrained["intent"] = family.get("intent", "balanced")
    bounds_overrides = family.get("bounds_overrides", {})
    for key in PROGRAM_FIELD_NAMES:
        if key not in constrained or constrained.get(key) is None:
            continue
        bounds = deepcopy(global_bounds[key])
        if key in bounds_overrides:
            bounds["min"] = max(bounds["min"], float(bounds_overrides[key]["min"]))
            bounds["max"] = min(bounds["max"], float(bounds_overrides[key]["max"]))
        value = float(constrained[key])
        if key == "start_t":
            constrained[key] = int(round(max(bounds["min"], min(bounds["max"], value))))
        else:
            constrained[key] = float(max(bounds["min"], min(bounds["max"], value)))
    return constrained


def apply_gen0_critic(family_prior, critic_payload, base_family_lookup):
    updated = deepcopy(family_prior)
    families = updated.get("families", [])
    budget_lookup = {item["family_id"]: float(item["new_budget_share"]) for item in critic_payload.get("family_budget_update", [])}
    directives = {item["family_id"]: item for item in critic_payload.get("mutation_directives", [])}
    for family in families:
        family_id = family["family_id"]
        if family_id in budget_lookup:
            family["budget_share"] = budget_lookup[family_id]
        directive = directives.get(family_id)
        if directive:
            family["increase_fields"] = list(directive.get("increase", []))
            family["decrease_fields"] = list(directive.get("decrease", []))
            family["freeze_fields"] = list(directive.get("freeze", []))
    normalized_total = sum(max(0.0, float(family["budget_share"])) for family in families)
    if normalized_total > 1e-8:
        for family in families:
            family["budget_share"] = float(max(0.0, family["budget_share"]) / normalized_total)

    preserve = set(critic_payload.get("preserve_family_ids", []))
    drop = set(critic_payload.get("drop_family_ids", []))
    if preserve or drop:
        filtered = []
        for family in families:
            if family["family_id"] in drop and family["family_id"] not in preserve:
                continue
            filtered.append(family)
        families = filtered

    for variant in critic_payload.get("spawn_variants", []):
        source_id = str(variant.get("from_family_id", ""))
        if source_id not in base_family_lookup:
            continue
        source = deepcopy(base_family_lookup[source_id])
        source["family_id"] = str(variant.get("new_family_id", f"{source_id}_variant"))
        if "intent" in variant:
            source["intent"] = str(variant["intent"])
        source["spawned_from"] = source_id
        source["spawn_edit_rules"] = list(variant.get("edit_rules", []))
        families.append(source)
    updated["families"] = families
    updated["critic"] = deepcopy(critic_payload)
    return updated
