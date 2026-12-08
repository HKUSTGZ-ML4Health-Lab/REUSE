import json

from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdMolDescriptors


ALLOWED_SITE_HINTS = [
    "terminal_oh",
    "terminal_nh",
    "hetero_adjacent_sp3",
    "methyl_on_hetero",
    "small_hydrophobe_site",
    "aryl_small_substituent_site",
    "small_ring_edge",
]

ALLOWED_EDIT_OPERATIONS = [
    "oh_to_nh2",
    "o_to_nh",
    "nh_to_o",
    "methyl_to_f",
    "methyl_to_cl",
    "add_oh",
    "demethylate",
    "add_nh2",
    "add_f",
    "add_cl",
    "methylate",
    "hydroxyl_to_f",
    "terminal_oh_to_f",
    "small_alkyl_trim",
    "small_alkyl_extend",
    "amide_like_polarize",
]

SITE_OPERATION_COMPATIBILITY = {
    "terminal_oh": {"oh_to_nh2", "o_to_nh", "hydroxyl_to_f", "terminal_oh_to_f", "demethylate"},
    "terminal_nh": {"nh_to_o", "add_oh", "demethylate"},
    "hetero_adjacent_sp3": {"add_oh", "add_nh2", "amide_like_polarize"},
    "methyl_on_hetero": {"demethylate", "methyl_to_f", "methyl_to_cl", "small_alkyl_trim"},
    "small_hydrophobe_site": {"methyl_to_f", "methyl_to_cl", "add_oh", "add_nh2", "add_f", "add_cl", "methylate", "small_alkyl_trim", "small_alkyl_extend"},
    "aryl_small_substituent_site": {"methyl_to_f", "methyl_to_cl", "add_f", "add_cl", "add_oh"},
    "small_ring_edge": {"add_oh", "add_nh2", "amide_like_polarize"},
}


def _safe_smiles(mol):
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
    except Exception:
        return ""


def _sanitize_mol(mol):
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        return Chem.RemoveHs(mol)
    except Exception:
        return None


def _copy_mol(mol):
    return None if mol is None else Chem.Mol(mol)


def _replace_atomic_num(mol, atom_idx, atomic_num):
    rw = Chem.RWMol(_copy_mol(mol))
    atom = rw.GetAtomWithIdx(int(atom_idx))
    atom.SetAtomicNum(int(atomic_num))
    atom.SetFormalCharge(0)
    atom.SetNumExplicitHs(0)
    atom.SetNoImplicit(False)
    return _sanitize_mol(rw.GetMol())


def _add_terminal_atom(mol, parent_idx, atomic_num):
    rw = Chem.RWMol(_copy_mol(mol))
    new_idx = rw.AddAtom(Chem.Atom(int(atomic_num)))
    rw.AddBond(int(parent_idx), int(new_idx), Chem.BondType.SINGLE)
    return _sanitize_mol(rw.GetMol())


def _remove_atom(mol, atom_idx):
    rw = Chem.RWMol(_copy_mol(mol))
    rw.RemoveAtom(int(atom_idx))
    return _sanitize_mol(rw.GetMol())


def _heavy_neighbors(atom):
    return [nbr for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() > 1]


def _is_terminal(atom):
    return len(_heavy_neighbors(atom)) == 1


def _is_sp3_carbon(atom):
    return atom.GetAtomicNum() == 6 and atom.GetHybridization() == Chem.rdchem.HybridizationType.SP3


def _site_priority(atom, site_hint, intent):
    heavy_nbrs = _heavy_neighbors(atom)
    hetero_nbrs = sum(1 for nbr in heavy_nbrs if nbr.GetAtomicNum() not in (6, 1))
    aromatic_nbrs = sum(1 for nbr in heavy_nbrs if nbr.GetIsAromatic())
    score = 0.0
    if site_hint in ("terminal_oh", "terminal_nh"):
        score += 3.0
    if site_hint in ("hetero_adjacent_sp3", "methyl_on_hetero"):
        score += 2.0
    if site_hint == "aryl_small_substituent_site":
        score += 1.0 + aromatic_nbrs
    if intent in ("rescue_a", "chem_repair"):
        score += 1.5 * hetero_nbrs
    elif intent == "rescue_b":
        score += 1.0 * max(0, 2 - hetero_nbrs)
    else:
        score += 0.5 * hetero_nbrs
    score -= 0.01 * atom.GetIdx()
    return float(score)


def find_editable_sites(mol):
    mol = _sanitize_mol(_copy_mol(mol))
    if mol is None:
        return {}
    sites = {key: [] for key in ALLOWED_SITE_HINTS}
    for atom in mol.GetAtoms():
        heavy_neighbors = _heavy_neighbors(atom)
        if not heavy_neighbors:
            continue
        if atom.GetAtomicNum() == 8 and not atom.IsInRing() and _is_terminal(atom):
            nbr = heavy_neighbors[0]
            if nbr.GetAtomicNum() == 6:
                sites["terminal_oh"].append(atom.GetIdx())
        if atom.GetAtomicNum() == 7 and not atom.IsInRing() and _is_terminal(atom):
            nbr = heavy_neighbors[0]
            if nbr.GetAtomicNum() == 6:
                sites["terminal_nh"].append(atom.GetIdx())
        if _is_sp3_carbon(atom) and not atom.IsInRing():
            if any(nbr.GetAtomicNum() not in (1, 6) for nbr in heavy_neighbors):
                sites["hetero_adjacent_sp3"].append(atom.GetIdx())
        if atom.GetAtomicNum() == 6 and not atom.IsInRing() and _is_terminal(atom):
            nbr = heavy_neighbors[0]
            if nbr.GetAtomicNum() not in (1, 6):
                sites["methyl_on_hetero"].append(atom.GetIdx())
        if atom.GetAtomicNum() == 6 and not atom.IsInRing() and _is_terminal(atom):
            sites["small_hydrophobe_site"].append(atom.GetIdx())
        if atom.GetAtomicNum() == 6 and not atom.IsInRing() and _is_terminal(atom):
            nbr = heavy_neighbors[0]
            if nbr.GetIsAromatic():
                sites["aryl_small_substituent_site"].append(atom.GetIdx())
        if atom.IsInRing() and not atom.GetIsAromatic():
            ext_heavy = [nbr for nbr in heavy_neighbors if not nbr.IsInRing()]
            if ext_heavy:
                sites["small_ring_edge"].append(atom.GetIdx())
    return {key: sorted(set(vals)) for key, vals in sites.items() if vals}


def build_action_catalog(parent_mol, intent="balanced"):
    parent_mol = _sanitize_mol(_copy_mol(parent_mol))
    if parent_mol is None:
        return []
    sites = find_editable_sites(parent_mol)
    catalog = []
    for site_hint, atom_indices in sites.items():
        allowed_ops = SITE_OPERATION_COMPATIBILITY.get(site_hint, set())
        for atom_idx in atom_indices:
            atom = parent_mol.GetAtomWithIdx(int(atom_idx))
            priority = _site_priority(atom, site_hint, intent)
            for operation in allowed_ops:
                catalog.append({
                    "site_hint": str(site_hint),
                    "atom_idx": int(atom_idx),
                    "operation": str(operation),
                    "priority": float(priority),
                })
    catalog.sort(key=lambda item: (-float(item["priority"]), int(item["atom_idx"]), item["operation"]))
    return catalog


def _apply_operation(parent_mol, atom_idx, operation):
    atom_idx = int(atom_idx)
    if operation == "oh_to_nh2":
        return _replace_atomic_num(parent_mol, atom_idx, 7)
    if operation == "o_to_nh":
        return _replace_atomic_num(parent_mol, atom_idx, 7)
    if operation == "nh_to_o":
        return _replace_atomic_num(parent_mol, atom_idx, 8)
    if operation == "methyl_to_f":
        return _replace_atomic_num(parent_mol, atom_idx, 9)
    if operation == "methyl_to_cl":
        return _replace_atomic_num(parent_mol, atom_idx, 17)
    if operation == "add_oh":
        return _add_terminal_atom(parent_mol, atom_idx, 8)
    if operation == "add_nh2":
        return _add_terminal_atom(parent_mol, atom_idx, 7)
    if operation == "add_f":
        return _add_terminal_atom(parent_mol, atom_idx, 9)
    if operation == "add_cl":
        return _add_terminal_atom(parent_mol, atom_idx, 17)
    if operation == "methylate":
        return _add_terminal_atom(parent_mol, atom_idx, 6)
    if operation == "hydroxyl_to_f":
        return _replace_atomic_num(parent_mol, atom_idx, 9)
    if operation == "terminal_oh_to_f":
        return _replace_atomic_num(parent_mol, atom_idx, 9)
    if operation == "demethylate":
        return _remove_atom(parent_mol, atom_idx)
    if operation == "small_alkyl_trim":
        return _remove_atom(parent_mol, atom_idx)
    if operation == "small_alkyl_extend":
        return _add_terminal_atom(parent_mol, atom_idx, 6)
    if operation == "amide_like_polarize":
        return _add_terminal_atom(parent_mol, atom_idx, 8)
    return None


def generate_products_from_action(parent_mol, site_hint, operation, intent="balanced", max_products=2):
    parent_mol = _sanitize_mol(_copy_mol(parent_mol))
    if parent_mol is None:
        return []
    if site_hint not in ALLOWED_SITE_HINTS or operation not in ALLOWED_EDIT_OPERATIONS:
        return []
    sites = find_editable_sites(parent_mol)
    atom_indices = list(sites.get(site_hint, []))
    if not atom_indices:
        return []
    scored = []
    for atom_idx in atom_indices:
        atom = parent_mol.GetAtomWithIdx(int(atom_idx))
        scored.append((_site_priority(atom, site_hint, intent), int(atom_idx)))
    scored.sort(key=lambda item: (-float(item[0]), int(item[1])))
    products = []
    seen = {_safe_smiles(parent_mol)}
    for _, atom_idx in scored:
        mol = _apply_operation(parent_mol, atom_idx, operation)
        smiles = _safe_smiles(mol)
        if not smiles or smiles in seen:
            continue
        seen.add(smiles)
        desc = {
            "edited_smiles": smiles,
            "site_hint": str(site_hint),
            "operation": str(operation),
            "atom_idx": int(atom_idx),
            "intent": str(intent),
        }
        products.append({
            "mol": mol,
            "smiles": smiles,
            "site_hint": str(site_hint),
            "operation": str(operation),
            "atom_idx": int(atom_idx),
            "intent": str(intent),
            "descriptor": json.dumps(desc, ensure_ascii=True, sort_keys=True),
        })
        if len(products) >= max(1, int(max_products)):
            break
    return products


def build_rule_action_proposals(parent_mol, max_actions=4):
    catalog = build_action_catalog(parent_mol, intent="balanced")
    seen = set()
    proposals = []
    for item in catalog:
        key = (str(item["site_hint"]), str(item["operation"]))
        if key in seen:
            continue
        seen.add(key)
        proposals.append({
            "edit_site_hint": str(item["site_hint"]),
            "edit_operation": str(item["operation"]),
            "edit_intent": "balanced",
            "confidence": "medium",
            "edit_rationale_tag": "rule_action",
        })
        if len(proposals) >= max(0, int(max_actions)):
            break
    return proposals


def build_rankable_action_catalog(parent_mol, intent="balanced", max_candidates=8, max_products_per_action=1):
    parent_mol = _sanitize_mol(_copy_mol(parent_mol))
    if parent_mol is None:
        return []
    parent_smiles = _safe_smiles(parent_mol)
    parent_fp = Chem.RDKFingerprint(parent_mol)
    parent_atom_count = int(parent_mol.GetNumHeavyAtoms())
    parent_ring_count = int(rdMolDescriptors.CalcNumRings(parent_mol))
    catalog = []
    seen_smiles = {parent_smiles}
    seen_signatures = set()
    action_catalog = build_action_catalog(parent_mol, intent=intent)
    for item in action_catalog:
        products = generate_products_from_action(
            parent_mol,
            str(item["site_hint"]),
            str(item["operation"]),
            intent=intent,
            max_products=max(1, int(max_products_per_action)),
        )
        for product in products:
            mol = _sanitize_mol(product.get("mol"))
            smiles = _safe_smiles(mol)
            if not smiles or smiles in seen_smiles:
                continue
            fingerprint = Chem.RDKFingerprint(mol)
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_fp, fingerprint)) if fingerprint is not None else 0.0
            atom_count = int(mol.GetNumHeavyAtoms())
            ring_count = int(rdMolDescriptors.CalcNumRings(mol))
            candidate_signature = f"{item['site_hint']}|{item['operation']}|{product.get('atom_idx', -1)}|{smiles}"
            if candidate_signature in seen_signatures:
                continue
            seen_signatures.add(candidate_signature)
            seen_smiles.add(smiles)
            catalog.append({
                "candidate_id": f"cand_{len(catalog):03d}",
                "candidate_signature": candidate_signature,
                "site_hint": str(item["site_hint"]),
                "operation": str(item["operation"]),
                "intent_default": str(intent),
                "atom_idx": int(product.get("atom_idx", -1)),
                "priority": float(item.get("priority", 0.0)),
                "edited_smiles": smiles,
                "tanimoto": float(tanimoto),
                "atom_delta": abs(int(atom_count) - int(parent_atom_count)),
                "ring_delta": abs(int(ring_count) - int(parent_ring_count)),
                "descriptor": str(product.get("descriptor", "")),
                "mol": mol,
            })
            if len(catalog) >= max(1, int(max_candidates)):
                return catalog
    return catalog
