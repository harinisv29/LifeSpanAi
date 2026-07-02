"""
SHAP feature attribution for a single patient's predicted 5-year survival
probability. DeepHit isn't a model SHAP can introspect directly, so it's
treated as a black box: model.predict_5yr_survival_from_scaled() is the
function being explained, using a sample of training patients as the
background distribution.
"""
import numpy as np
import shap

import model as deephit_model
from preprocess import FEATURE_ORDER, FEATURE_SPECS

_explainer = None


def _get_explainer():
    global _explainer
    if _explainer is None:
        background = deephit_model.get_shap_background()
        _explainer = shap.KernelExplainer(deephit_model.predict_5yr_survival_from_scaled, background)
    return _explainer


def explain_patient(x_scaled: np.ndarray, raw_features: dict) -> dict:
    """
    x_scaled: (1, n_features) scaled feature row for the patient being explained.
    raw_features: the same patient's raw (unscaled) input values, for display.

    Returns {"feature": [...labels], "value": [...raw values], "contribution": [...SHAP values]},
    sorted by absolute contribution, largest first. Positive contribution
    means the feature pushed 5-year survival probability down (higher risk);
    negative means it pushed survival probability up.
    """
    explainer = _get_explainer()
    raw_shap = explainer.shap_values(x_scaled, nsamples=200, silent=True)

    shap_values = np.asarray(raw_shap[0] if isinstance(raw_shap, list) else raw_shap).reshape(-1)
    # SHAP is computed against survival probability (higher = better), but
    # contributions are reported as risk-direction so they read naturally
    # alongside "higher contribution = more concerning": flip the sign.
    risk_contributions = (-shap_values).tolist()

    labels = [FEATURE_SPECS[key]["label"] for key in FEATURE_ORDER]
    raw_values = [raw_features.get(key, FEATURE_SPECS[key]["default"]) for key in FEATURE_ORDER]

    order = np.argsort(-np.abs(risk_contributions))
    return {
        "feature": [labels[i] for i in order],
        "value": [raw_values[i] for i in order],
        "contribution": [round(float(risk_contributions[i]), 5) for i in order],
    }
