"""
Patient feature definitions (single source of truth) and preprocessing for
the kidney transplant survival model. train.py, model.py, explain.py and
app.py all import FEATURE_ORDER / FEATURE_SPECS from here so the feature
list never drifts between the synthetic data generator, the trained model,
and the web form.

Scope: this demo focuses on kidney transplant recipients, the most common
and best-studied solid-organ transplant for survival modeling.
"""
import numpy as np

# direction: "higher_risk" means larger values are associated with worse
# survival in the synthetic data generator (train.py); used there to build
# a clinically plausible hazard function, not used at inference time.
FEATURE_SPECS = {
    "recipient_age": {
        "label": "Recipient Age", "unit": "years", "type": "continuous",
        "min": 18, "max": 80, "default": 50, "direction": "higher_risk",
    },
    "donor_age": {
        "label": "Donor Age", "unit": "years", "type": "continuous",
        "min": 5, "max": 75, "default": 40, "direction": "higher_risk",
    },
    "recipient_bmi": {
        "label": "Recipient BMI", "unit": "kg/m²", "type": "continuous",
        "min": 15, "max": 45, "default": 25, "direction": "higher_risk",
    },
    "dialysis_duration_years": {
        "label": "Dialysis Duration", "unit": "years", "type": "continuous",
        "min": 0, "max": 15, "default": 2, "direction": "higher_risk",
    },
    "hla_mismatch": {
        "label": "HLA Mismatch", "unit": "0-6", "type": "ordinal",
        "min": 0, "max": 6, "default": 3, "direction": "higher_risk",
    },
    "cold_ischemia_time_hours": {
        "label": "Cold Ischemia Time", "unit": "hours", "type": "continuous",
        "min": 0, "max": 40, "default": 12, "direction": "higher_risk",
    },
    "donor_type_living": {
        "label": "Living Donor", "unit": "0=Deceased, 1=Living", "type": "binary",
        "min": 0, "max": 1, "default": 0, "direction": "lower_risk",
    },
    "recipient_diabetes": {
        "label": "Recipient Diabetes", "unit": "0=No, 1=Yes", "type": "binary",
        "min": 0, "max": 1, "default": 0, "direction": "higher_risk",
    },
    "panel_reactive_antibody": {
        "label": "Panel Reactive Antibody (PRA)", "unit": "%", "type": "continuous",
        "min": 0, "max": 100, "default": 10, "direction": "higher_risk",
    },
    "delayed_graft_function": {
        "label": "Delayed Graft Function", "unit": "0=No, 1=Yes", "type": "binary",
        "min": 0, "max": 1, "default": 0, "direction": "higher_risk",
    },
    "creatinine_at_discharge": {
        "label": "Creatinine at Discharge", "unit": "mg/dL", "type": "continuous",
        "min": 0.5, "max": 5.0, "default": 1.2, "direction": "higher_risk",
    },
    "recipient_sex_male": {
        "label": "Recipient Sex", "unit": "0=Female, 1=Male", "type": "binary",
        "min": 0, "max": 1, "default": 0, "direction": "higher_risk",
    },
}

FEATURE_ORDER = list(FEATURE_SPECS.keys())


def build_feature_vector(raw: dict) -> np.ndarray:
    """
    raw: dict of {feature_name: value} from the web form or an API call.
    Missing fields fall back to their clinical default; values are clipped
    to the valid range so a bad/out-of-range input can't break the model.
    Returns a (1, n_features) float32 array in FEATURE_ORDER.
    """
    values = []
    for key in FEATURE_ORDER:
        spec = FEATURE_SPECS[key]
        try:
            value = float(raw.get(key, spec["default"]))
        except (TypeError, ValueError):
            value = float(spec["default"])
        value = float(np.clip(value, spec["min"], spec["max"]))
        values.append(value)
    return np.array([values], dtype=np.float32)
