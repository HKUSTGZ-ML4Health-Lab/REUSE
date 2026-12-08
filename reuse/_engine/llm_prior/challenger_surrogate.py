import os
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors


SURROGATE_VERSION = "v11_linear_knn_v1"


def _safe_float(value, default=0.0):
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _safe_int(value, default=0):
    try:
        if value is None:
            return int(default)
        return int(value)
    except Exception:
        return int(default)


def _mol_from_record(record):
    mol = record.get("mol")
    if mol is not None:
        return mol
    smiles = str(record.get("edited_smiles", "") or record.get("smiles", "") or "")
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return Chem.RemoveHs(mol)
    except Exception:
        return None


def _operator_hash(site_hint: str, operation: str) -> Tuple[float, float]:
    token = f"{site_hint}|{operation}"
    code = sum(ord(ch) for ch in token)
    return float((code % 17) / 16.0), float((code % 31) / 30.0)


def featurize_candidate_record(record: Dict) -> np.ndarray:
    summary = dict(record.get("summary", {}))
    parent = dict(record.get("parent_record", {}))
    parent_summary = dict(parent.get("summary", {}))
    mol = _mol_from_record(record)
    ring_count = 0.0
    hetero_ratio = 0.0
    logp = 0.0
    if mol is not None:
        try:
            ring_count = float(rdMolDescriptors.CalcNumRings(mol))
        except Exception:
            ring_count = 0.0
        try:
            heavy = max(1, int(mol.GetNumHeavyAtoms()))
            hetero = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))
            hetero_ratio = float(hetero) / float(heavy)
        except Exception:
            hetero_ratio = 0.0
        try:
            logp = float(Crippen.MolLogP(mol))
        except Exception:
            logp = 0.0
    op_hash_1, op_hash_2 = _operator_hash(
        str(record.get("edit_site_hint", "") or record.get("site_hint", "")),
        str(record.get("edit_operation", "") or record.get("operation", "")),
    )
    weak_target = str(parent.get("weak_target", "target_b"))
    chem_fragile = 1.0 if bool(parent.get("chem_fragile", False)) else 0.0
    return np.array(
        [
            _safe_float(summary.get("qed")),
            _safe_float(summary.get("sa")),
            float(_safe_int(summary.get("lipinski"))),
            _safe_float(summary.get("mw")) / 500.0,
            _safe_float(summary.get("tpsa")) / 150.0,
            ring_count / 8.0,
            hetero_ratio,
            logp / 5.0,
            _safe_float(record.get("tanimoto_to_parent", record.get("tanimoto"))) ,
            float(_safe_int(record.get("atom_delta"))) / 4.0,
            float(_safe_int(record.get("ring_delta"))) / 2.0,
            1.0 if weak_target == "target_a" else 0.0,
            1.0 if weak_target == "target_b" else 0.0,
            chem_fragile,
            _safe_float(parent_summary.get("qed")),
            _safe_float(parent_summary.get("sa")),
            _safe_float(parent.get("raw_full_target_a")) / 12.0,
            _safe_float(parent.get("raw_full_target_b")) / 12.0,
            op_hash_1,
            op_hash_2,
        ],
        dtype=np.float64,
    )


def _record_label(record: Dict, acceptance_entry: Dict) -> float:
    chemistry_checks = dict(acceptance_entry.get("chemistry_checks", {}))
    dock_checks = dict(acceptance_entry.get("dock_checks", {}))
    accepted = bool(acceptance_entry.get("accepted", False))
    label = 0.0
    label += 1.50 if accepted else 0.0
    label += 0.60 if chemistry_checks.get("qed_ok") else -0.35
    label += 0.60 if chemistry_checks.get("sa_ok") else -0.35
    label += 0.25 if chemistry_checks.get("lipinski_ok") else -0.15
    label += 0.55 if dock_checks.get("target_a_better") else -0.10
    label += 0.55 if dock_checks.get("target_b_better") else -0.10
    label += 0.40 if dock_checks.get("combined_better") else -0.10
    label += 0.40 if dock_checks.get("bottleneck_better") else -0.10
    parent = dict(record.get("parent_record", {}))
    parent_combined = _safe_float(parent.get("raw_full_combined"), default=np.nan)
    parent_bottleneck = _safe_float(parent.get("raw_full_bottleneck"), default=np.nan)
    chal_combined = _safe_float(record.get("raw_full_combined"), default=np.nan)
    chal_bottleneck = _safe_float(record.get("raw_full_bottleneck"), default=np.nan)
    if np.isfinite(parent_combined) and np.isfinite(chal_combined):
        label += 0.20 * float(parent_combined - chal_combined)
    if np.isfinite(parent_bottleneck) and np.isfinite(chal_bottleneck):
        label += 0.25 * float(parent_bottleneck - chal_bottleneck)
    label += 0.10 * float(_safe_float(record.get("summary", {}).get("qed")) - _safe_float(parent.get("summary", {}).get("qed")))
    label += 0.10 * float(_safe_float(record.get("summary", {}).get("sa")) - _safe_float(parent.get("summary", {}).get("sa")))
    return float(label)


def _load_sample(path: str):
    if not path or not os.path.exists(path):
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None


def _collect_records_from_sample(sample: Dict) -> List[Tuple[Dict, Dict]]:
    paired = []
    if not isinstance(sample, dict):
        return paired
    candidate_sets = [
        sample.get("v10_rule_exploit_records", []),
        sample.get("v10_1_rule_product_records", []),
        sample.get("v10_2_rule_product_records", []),
        sample.get("v10_2_llm_product_records", []),
    ]
    logs = (
        list(sample.get("v10_acceptance_log", []))
        + list(sample.get("v10_1_acceptance_log", []))
        + list(sample.get("v10_2_acceptance_log", []))
    )
    by_name = {}
    for group in candidate_sets:
        for item in list(group or []):
            if not isinstance(item, dict):
                continue
            by_name[str(item.get("name", ""))] = dict(item)
    for entry in logs:
        if not isinstance(entry, dict):
            continue
        challenger_name = str(entry.get("challenger_name", ""))
        record = by_name.get(challenger_name)
        if record is None:
            continue
        if record.get("parent_record") is None:
            continue
        paired.append((record, dict(entry)))
    return paired


def _default_history_paths(root_dir: str) -> List[str]:
    root_dir = os.path.abspath(root_dir)
    return [
        os.path.join(root_dir, "outputs", "sman8_v9_idx3000_archive_full", "346", "128", "sample.pt"),
        os.path.join(root_dir, "outputs", "sman8_v10_idx3000_hybrid_full", "346", "128", "sample.pt"),
        os.path.join(root_dir, "outputs", "sman8_v10_1_idx3000_hybrid_full", "346", "128", "sample.pt"),
        os.path.join(root_dir, "outputs", "sman8_v10_2_idx3000_hybrid_full", "346", "128", "sample.pt"),
    ]


def fit_surrogate_from_history(root_dir: str, extra_paths: Iterable[str] = None) -> Dict:
    paths = _default_history_paths(root_dir)
    for path in list(extra_paths or []):
        if path and path not in paths:
            paths.append(path)
    features = []
    labels = []
    training_count = 0
    for path in paths:
        sample = _load_sample(path)
        for record, entry in _collect_records_from_sample(sample):
            features.append(featurize_candidate_record(record))
            labels.append(_record_label(record, entry))
            training_count += 1
    if not features:
        return {
            "version": SURROGATE_VERSION,
            "trained": False,
            "training_count": 0,
            "feature_mean": None,
            "feature_scale": None,
            "weights": None,
            "train_features": np.zeros((0, 20), dtype=np.float64),
            "train_labels": np.zeros((0,), dtype=np.float64),
        }
    x = np.vstack(features)
    y = np.asarray(labels, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x_norm = (x - mean) / scale
    reg = 0.25
    xtx = x_norm.T @ x_norm
    weights = np.linalg.solve(xtx + reg * np.eye(xtx.shape[0], dtype=np.float64), x_norm.T @ y)
    return {
        "version": SURROGATE_VERSION,
        "trained": True,
        "training_count": int(training_count),
        "feature_mean": mean,
        "feature_scale": scale,
        "weights": weights,
        "train_features": x_norm,
        "train_labels": y,
    }


def score_candidate_record(model: Dict, record: Dict) -> Dict:
    feature = featurize_candidate_record(record)
    if not model or not bool(model.get("trained", False)):
        heuristic = (
            0.55 * _safe_float(record.get("summary", {}).get("qed"))
            + 0.45 * _safe_float(record.get("summary", {}).get("sa"))
            + 0.25 * _safe_float(record.get("tanimoto_to_parent", record.get("tanimoto")))
            - 0.10 * float(_safe_int(record.get("atom_delta")))
            - 0.05 * float(_safe_int(record.get("ring_delta")))
        )
        return {
            "surrogate_score": float(heuristic),
            "surrogate_linear": float(heuristic),
            "surrogate_neighbor": float(heuristic),
            "surrogate_training_count": 0,
        }
    mean = np.asarray(model["feature_mean"], dtype=np.float64)
    scale = np.asarray(model["feature_scale"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    x_norm = (feature - mean) / scale
    linear = float(x_norm @ weights)
    train_features = np.asarray(model.get("train_features", np.zeros((0, x_norm.shape[0]))), dtype=np.float64)
    train_labels = np.asarray(model.get("train_labels", np.zeros((0,))), dtype=np.float64)
    neighbor = 0.0
    if train_features.shape[0] > 0:
        distances = np.linalg.norm(train_features - x_norm[None, :], axis=1)
        nearest = np.argsort(distances)[: min(5, len(distances))]
        inv = 1.0 / (distances[nearest] + 1e-4)
        neighbor = float(np.sum(train_labels[nearest] * inv) / np.sum(inv))
    score = 0.65 * linear + 0.35 * neighbor
    return {
        "surrogate_score": float(score),
        "surrogate_linear": float(linear),
        "surrogate_neighbor": float(neighbor),
        "surrogate_training_count": int(model.get("training_count", 0)),
    }
