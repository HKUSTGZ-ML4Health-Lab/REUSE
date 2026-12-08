import os
from typing import Dict, Iterable, List

import numpy as np

try:
    from lightgbm import LGBMRegressor  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    XGBRegressor = None

from .challenger_surrogate import (
    _collect_records_from_sample,
    _default_history_paths,
    _load_sample,
    _safe_float,
    featurize_candidate_record,
    fit_surrogate_from_history,
    score_candidate_record,
)


DELTA_SURROGATE_VERSION = "v11_1_delta_factory_v1"


def _target_names() -> List[str]:
    return [
        "delta_self",
        "delta_cross",
        "delta_combined",
        "delta_bottleneck",
        "delta_qed",
        "delta_sa",
    ]


def _record_targets(record: Dict) -> Dict[str, float]:
    parent = dict(record.get("parent_record", {}))
    summary = dict(record.get("summary", {}))
    parent_summary = dict(parent.get("summary", {}))
    return {
        "delta_self": _safe_float(parent.get("raw_full_target_a")) - _safe_float(record.get("raw_full_target_a")),
        "delta_cross": _safe_float(parent.get("raw_full_target_b")) - _safe_float(record.get("raw_full_target_b")),
        "delta_combined": _safe_float(parent.get("raw_full_combined")) - _safe_float(record.get("raw_full_combined")),
        "delta_bottleneck": _safe_float(parent.get("raw_full_bottleneck")) - _safe_float(record.get("raw_full_bottleneck")),
        "delta_qed": _safe_float(summary.get("qed")) - _safe_float(parent_summary.get("qed")),
        "delta_sa": _safe_float(summary.get("sa")) - _safe_float(parent_summary.get("sa")),
    }


def _ridge_fit(x: np.ndarray, y: np.ndarray, reg: float = 0.35) -> np.ndarray:
    xtx = x.T @ x
    return np.linalg.solve(xtx + reg * np.eye(xtx.shape[0], dtype=np.float64), x.T @ y)


def _fit_tree_backend(x: np.ndarray, y: np.ndarray):
    if LGBMRegressor is not None:
        try:
            model = LGBMRegressor(
                n_estimators=96,
                learning_rate=0.06,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                min_child_samples=3,
                random_state=2021,
            )
            model.fit(x, y)
            return "lightgbm", model
        except Exception:
            pass
    if XGBRegressor is not None:
        try:
            model = XGBRegressor(
                n_estimators=96,
                learning_rate=0.06,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=2021,
                verbosity=0,
            )
            model.fit(x, y)
            return "xgboost", model
        except Exception:
            pass
    return None, None


def fit_delta_surrogate_from_history(root_dir: str, extra_paths: Iterable[str] = None) -> Dict:
    paths = _default_history_paths(root_dir)
    for path in list(extra_paths or []):
        if path and path not in paths:
            paths.append(path)
    features = []
    targets = {name: [] for name in _target_names()}
    training_count = 0
    for path in paths:
        sample = _load_sample(path)
        for record, _entry in _collect_records_from_sample(sample):
            feature = featurize_candidate_record(record)
            delta_targets = _record_targets(record)
            features.append(feature)
            for name in _target_names():
                targets[name].append(float(delta_targets[name]))
            training_count += 1
    base_model = fit_surrogate_from_history(root_dir, extra_paths=extra_paths)
    if not features:
        return {
            "version": DELTA_SURROGATE_VERSION,
            "trained": False,
            "backend": "none",
            "training_count": 0,
            "base_model": base_model,
            "feature_mean": None,
            "feature_scale": None,
            "weights": {},
            "trees": {},
        }
    x = np.vstack(features).astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x_norm = (x - mean) / scale
    backend = "ridge"
    weights = {}
    trees = {}
    for name in _target_names():
        y = np.asarray(targets[name], dtype=np.float64)
        tree_backend, tree_model = _fit_tree_backend(x_norm, y)
        if tree_model is not None:
            backend = tree_backend or backend
            trees[name] = tree_model
        else:
            weights[name] = _ridge_fit(x_norm, y)
    return {
        "version": DELTA_SURROGATE_VERSION,
        "trained": True,
        "backend": backend,
        "training_count": int(training_count),
        "base_model": base_model,
        "feature_mean": mean,
        "feature_scale": scale,
        "weights": weights,
        "trees": trees,
    }


def score_delta_candidate_record(model: Dict, record: Dict) -> Dict:
    base = score_candidate_record((model or {}).get("base_model", {}), record)
    parent = dict(record.get("parent_record", {}))
    summary = dict(record.get("summary", {}))
    parent_summary = dict(parent.get("summary", {}))
    delta_qed_obs = _safe_float(summary.get("qed")) - _safe_float(parent_summary.get("qed"))
    delta_sa_obs = _safe_float(summary.get("sa")) - _safe_float(parent_summary.get("sa"))
    feature = featurize_candidate_record(record)
    if not model or not bool(model.get("trained", False)):
        pred_self = 0.20 * float(base.get("surrogate_score", 0.0))
        pred_cross = 0.16 * float(base.get("surrogate_score", 0.0))
        pred_combined = 0.55 * float(base.get("surrogate_score", 0.0))
        pred_bottleneck = 0.45 * float(base.get("surrogate_score", 0.0))
        pred_qed = float(delta_qed_obs)
        pred_sa = float(delta_sa_obs)
    else:
        x_norm = (feature - np.asarray(model["feature_mean"], dtype=np.float64)) / np.asarray(model["feature_scale"], dtype=np.float64)
        preds = {}
        for name in _target_names():
            if name in model.get("trees", {}):
                preds[name] = float(model["trees"][name].predict(x_norm.reshape(1, -1))[0])
            else:
                preds[name] = float(x_norm @ np.asarray(model.get("weights", {}).get(name), dtype=np.float64))
        pred_self = preds["delta_self"]
        pred_cross = preds["delta_cross"]
        pred_combined = preds["delta_combined"]
        pred_bottleneck = preds["delta_bottleneck"]
        pred_qed = preds["delta_qed"]
        pred_sa = preds["delta_sa"]
    chem_risk = max(0.0, -pred_qed) + max(0.0, -pred_sa)
    rank_score = (
        0.55 * float(pred_combined)
        + 0.25 * float(pred_bottleneck)
        + 0.10 * float(pred_self)
        + 0.10 * float(pred_cross)
        - 0.35 * float(chem_risk)
        + 0.10 * float(base.get("surrogate_score", 0.0))
    )
    return {
        "pred_delta_self": float(pred_self),
        "pred_delta_cross": float(pred_cross),
        "pred_delta_combined": float(pred_combined),
        "pred_delta_bottleneck": float(pred_bottleneck),
        "pred_delta_qed": float(pred_qed),
        "pred_delta_sa": float(pred_sa),
        "pred_chem_risk": float(chem_risk),
        "surrogate_rank_score": float(rank_score),
        "delta_surrogate_backend": str(model.get("backend", "none")) if isinstance(model, dict) else "none",
        "delta_surrogate_training_count": int(model.get("training_count", 0)) if isinstance(model, dict) else 0,
        "surrogate_score": float(base.get("surrogate_score", 0.0)),
        "surrogate_linear": float(base.get("surrogate_linear", 0.0)),
        "surrogate_neighbor": float(base.get("surrogate_neighbor", 0.0)),
        "surrogate_training_count": int(base.get("surrogate_training_count", 0)),
    }
