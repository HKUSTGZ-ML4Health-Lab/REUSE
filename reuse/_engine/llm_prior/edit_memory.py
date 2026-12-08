import json
import os


def resolve_edit_memory_path(path_hint=""):
    if str(path_hint or "").strip():
        return os.path.abspath(str(path_hint))
    return os.path.join(os.path.dirname(__file__), "edit_memory.jsonl")


def load_edit_memory(path_hint=""):
    path = resolve_edit_memory_path(path_hint)
    if not os.path.exists(path):
        return []
    records = []
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records


def _atom_bin(target_atom_count):
    return int(max(0, int(target_atom_count)) // 4)


def build_memory_query(pair_summary, weak_target="target_b", chem_fragile=False):
    reference_profile = dict(pair_summary.get('reference_profile', {}))
    search_context = dict(pair_summary.get('search_context', {}))
    target_atom_count = int(pair_summary.get('target_atom_count', search_context.get('target_atom_count', 0)) or 0)
    return {
        'profile': str(reference_profile.get('profile', 'balanced')),
        'weak_target': str(weak_target if weak_target in ('target_a', 'target_b') else 'target_b'),
        'atom_bin': _atom_bin(target_atom_count),
        'chem_fragile': bool(chem_fragile),
    }


def _match_score(query, record):
    score = 0.0
    if str(record.get('profile')) == str(query.get('profile')):
        score += 3.0
    if str(record.get('weak_target')) == str(query.get('weak_target')):
        score += 2.0
    if int(record.get('atom_bin', -999)) == int(query.get('atom_bin', -998)):
        score += 1.0
    if bool(record.get('chem_fragile')) == bool(query.get('chem_fragile')):
        score += 1.0
    score += 0.6 * float(bool(record.get('final_top3', False)))
    score += 0.3 * max(0.0, float(record.get('full_dock_delta', 0.0)))
    score += 0.1 * max(0.0, float(record.get('score_only_delta', 0.0)))
    return float(score)


def retrieve_edit_memory(pair_summary, weak_target="target_b", chem_fragile=False, topk=4, path_hint=""):
    query = build_memory_query(pair_summary, weak_target=weak_target, chem_fragile=chem_fragile)
    records = load_edit_memory(path_hint)
    scored = []
    for record in records:
        scored.append((record, _match_score(query, record)))
    scored.sort(key=lambda item: (item[1], float(item[0].get('full_dock_delta', 0.0)), float(item[0].get('score_only_delta', 0.0))), reverse=True)
    chosen = []
    for record, score in scored[:max(0, int(topk))]:
        item = dict(record)
        item['memory_match_score'] = float(score)
        chosen.append(item)
    return chosen


def append_edit_memory_records(records, path_hint=""):
    path = resolve_edit_memory_path(path_hint)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    count = 0
    with open(path, 'a', encoding='utf-8') as handle:
        for record in records:
            if not isinstance(record, dict):
                continue
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
            count += 1
    return int(count)
