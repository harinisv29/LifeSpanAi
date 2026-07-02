"""
Loads the trained DeepHit network produced by train.py and exposes survival
predictions at 1/5/10 years. Also exposes a scaled-features-in,
5-year-survival-out function for explain.py's SHAP explainer to treat as a
black box.
"""
import os

import joblib
import numpy as np
import torch
import torchtuples as tt
from pycox.models import DeepHitSingle

from preprocess import FEATURE_ORDER, build_feature_vector
from utils import classify_risk, survival_at_time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

_scaler = None
_meta = None
_model = None


class ModelsNotTrainedError(RuntimeError):
    """Raised when models/*.pkl or deephit_model.pt are missing."""


def _models_exist() -> bool:
    required = ["scaler.pkl", "meta.pkl", "deephit_model.pt"]
    return all(os.path.exists(os.path.join(MODELS_DIR, name)) for name in required)


def _build_net(in_features: int, num_nodes: list, out_features: int) -> torch.nn.Module:
    return tt.practical.MLPVanilla(
        in_features, num_nodes=num_nodes, out_features=out_features,
        batch_norm=True, dropout=0.1,
    )


def _load():
    global _scaler, _meta, _model
    if _model is not None:
        return

    if not _models_exist():
        raise ModelsNotTrainedError(
            "Model files were not found in /models. Run `python train.py` "
            "once to generate the synthetic dataset and train the model."
        )

    _scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    _meta = joblib.load(os.path.join(MODELS_DIR, "meta.pkl"))

    net = _build_net(_meta["in_features"], _meta["num_nodes"], _meta["out_features"])
    net.load_state_dict(torch.load(os.path.join(MODELS_DIR, "deephit_model.pt"), map_location="cpu"))
    net.eval()

    duration_cuts = np.array(_meta["duration_cuts"])
    _model = DeepHitSingle(net, tt.optim.Adam, duration_index=duration_cuts)


def get_meta() -> dict:
    _load()
    return _meta


def get_shap_background() -> np.ndarray:
    _load()
    return _meta["shap_background"]


def scale_features(raw_features: dict) -> np.ndarray:
    _load()
    vector = build_feature_vector(raw_features)
    return _scaler.transform(vector).astype("float32")


def predict_5yr_survival_from_scaled(x_scaled: np.ndarray) -> np.ndarray:
    """
    x_scaled: (n_samples, n_features) already-scaled feature rows.
    Returns a 1-D array of 5-year survival probabilities. This is the
    black-box function SHAP's KernelExplainer perturbs and re-queries.
    """
    _load()
    x_scaled = np.asarray(x_scaled, dtype="float32")
    surv = _model.predict_surv_df(x_scaled)
    return np.array([survival_at_time(surv.iloc[:, [i]], 5.0) for i in range(surv.shape[1])])


def predict(raw_features: dict) -> dict:
    """
    raw_features: {feature_name: value} as entered on the web form.
    Returns survival probabilities at 1/5/10 years, the full survival
    curve, the overall risk level, and the model's validation concordance
    index (for transparency about model quality).
    """
    _load()
    x_scaled = scale_features(raw_features)
    surv = _model.predict_surv_df(x_scaled)  # one column (one patient)

    survival_1yr = survival_at_time(surv, 1.0)
    survival_5yr = survival_at_time(surv, 5.0)
    survival_10yr = survival_at_time(surv, 10.0)

    risk_level = classify_risk(survival_5yr, _meta["risk_thresholds"])

    return {
        "survival": {
            "1_year": round(survival_1yr, 4),
            "5_year": round(survival_5yr, 4),
            "10_year": round(survival_10yr, 4),
            "curve": {
                "years": [round(float(y), 3) for y in surv.index.values],
                "survival": [round(float(s), 4) for s in surv.iloc[:, 0].values],
            },
        },
        "risk_level": risk_level,
        "concordance_index": round(_meta["concordance_index"], 4),
        "x_scaled": x_scaled,
    }
