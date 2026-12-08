import json


SYSTEM_PROMPT = """You are an expert controller for a frozen diffusion search system for dual-target drug design.
You do not generate molecules.
You do not change model weights.
You only produce structured priors for search over input-time control programs.

Your task is to improve worst-target performance, balance between targets, and final docking quality under limited compute.
Favor robust search guidance over risky extreme suggestions.

Hard rules:
1. Return JSON only. No markdown. No explanations.
2. Every numeric value must respect the provided bounds.
3. Do not invent fields outside the requested schema.
4. Prefer conservative, search-efficient guidance.
5. Programs should remain chemically plausible: avoid overly large noise scale, overly large late noise, or extreme anchor bias unless strongly justified.
6. If the pair profile is lowmix or hydrophobic, avoid excessive TPSA-driving patterns.
7. If validity is low, reduce risk before increasing aggressiveness.
8. Always preserve at least one balanced family and one chemistry-safe family.
"""


def build_family_prior_prompt(pair_summary):
    return "\n".join(
        [
            "task_type: family_prior",
            "",
            "You are given a pair-level summary for a frozen diffusion input-search system.",
            "Design exactly 4 search families.",
            "Each family must define:",
            "- family_id",
            "- intent",
            "- budget_share",
            "- seed_program",
            "- active_dims",
            "- mutation_scale_overrides",
            "- bounds_overrides",
            "- failure_rules",
            "",
            "Design goals:",
            "- one balanced family",
            "- one rescue_a family",
            "- one rescue_b family",
            "- one chemistry-safe family",
            "- budget should prefer balanced + weak-target rescue",
            "- families should be semantically different, not tiny perturbations of each other",
            "- values must stay inside the provided bounds",
            "- seed_program should be realistic for the pair profile and chemical reference stats",
            "",
            "Use this input JSON:",
            json.dumps(pair_summary, ensure_ascii=True, sort_keys=True),
            "",
            'Return JSON following schema_name = "sman7_llm_family_prior_v1".',
        ]
    )


def build_gen0_critic_prompt(review_payload):
    return "\n".join(
        [
            "task_type: gen0_critic",
            "",
            "You are reviewing generation-0 search results from a frozen diffusion input-search system.",
            "You must not request extra evaluations.",
            "You only update family priorities and mutation directions for the next generation.",
            "",
            "Review goals:",
            "- improve worst-target behavior",
            "- preserve at least one balanced family",
            "- preserve chemistry safety when validity or QED/SA look fragile",
            "- reallocate budget toward promising families",
            "- if one target is consistently weaker, bias one family toward rescuing that target",
            "- if validity is low, reduce noise scale or late noise before increasing conflict strength",
            "- if balance gap is high, prefer increasing mid conflict over globally increasing noise",
            "",
            "Use this input JSON:",
            json.dumps(review_payload, ensure_ascii=True, sort_keys=True),
            "",
            'Return JSON following schema_name = "sman7_llm_gen0_critic_v1".',
        ]
    )
