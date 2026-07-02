"""
Generates the three human-facing report sections (doctor-level explanation,
patient-friendly explanation, risk summary) from a patient's survival
prediction and SHAP attributions.

Uses a local LLaMA 3 model via Ollama (https://ollama.com) when reachable;
falls back to a deterministic rule-based report otherwise (Ollama not
running, model not pulled, or any other failure), so a missing local LLM
setup never breaks the result page.
"""
import os

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
TOP_N_FACTORS = 5

_DOCTOR_SYSTEM = (
    "You are a clinical decision-support assistant for transplant nephrologists. Given a kidney "
    "transplant patient's predicted survival probabilities and SHAP feature attributions, write a "
    "concise clinical explanation (100-150 words) using appropriate medical terminology. The context "
    "separates factors into 'Top risk drivers' (pushing survival DOWN) and 'Top protective factors' "
    "(pushing survival UP). Reference both categories explicitly by their direction of effect. "
    "State findings only, do not recommend a specific treatment plan."
)
_PATIENT_SYSTEM = (
    "You are a compassionate patient educator explaining a transplant survival prediction in plain, "
    "non-technical language for someone with no medical background (100-150 words). Avoid jargon, "
    "avoid alarming language. The context lists both risk drivers and protective factors — "
    "describe protective factors as positive aspects of the patient's health, not as complications. "
    "End by encouraging the patient to discuss these results with their transplant team."
)
_RISK_SUMMARY_SYSTEM = (
    "Summarize this kidney transplant patient's risk level and the single most important reason for "
    "it in 2-3 plain-language sentences. If protective factors are present, acknowledge them briefly."
)


def _format_factors(shap_result: dict, n: int = TOP_N_FACTORS) -> tuple:
    """
    Splits SHAP values into two explicit lists before building the LLM prompt so
    the model never conflates protective factors (negative contribution) with risk
    drivers (positive contribution). Returns (risk_drivers_str, protective_str).
    """
    risk_drivers = []
    protective_factors = []
    for feature, value, contribution in zip(
        shap_result["feature"][:n], shap_result["value"][:n], shap_result["contribution"][:n]
    ):
        entry = f"- {feature} = {value} (contribution {contribution:+.3f})"
        if contribution > 0:
            risk_drivers.append(entry)
        else:
            protective_factors.append(entry)

    risk_str       = "\n".join(risk_drivers)       or "- None identified"
    protective_str = "\n".join(protective_factors) or "- None identified"
    return risk_str, protective_str


def _build_context(survival: dict, risk_level: str, shap_result: dict) -> str:
    risk_drivers, protective_factors = _format_factors(shap_result)
    return (
        f"Risk level: {risk_level}\n"
        f"1-year survival probability: {survival['1_year'] * 100:.1f}%\n"
        f"5-year survival probability: {survival['5_year'] * 100:.1f}%\n"
        f"10-year survival probability: {survival['10_year'] * 100:.1f}%\n"
        f"Top risk drivers (SHAP values pushing survival DOWN / risk UP):\n"
        f"{risk_drivers}\n"
        f"Top protective factors (SHAP values pushing survival UP / risk DOWN):\n"
        f"{protective_factors}"
    )


def _rule_based_reports(survival: dict, risk_level: str, shap_result: dict) -> dict:
    context = _build_context(survival, risk_level, shap_result)

    # Pick the top risk driver (positive contribution) for the summary sentence;
    # fall back to the top-magnitude feature if all contributions are protective.
    top, top_direction = "the modeled risk factors", "influencing"
    for feat, contrib in zip(shap_result["feature"], shap_result["contribution"]):
        if contrib > 0:
            top, top_direction = feat, "increasing"
            break
    else:
        if shap_result["feature"]:
            top, top_direction = shap_result["feature"][0], "reducing"

    doctor_report = (
        f"This patient is classified as {risk_level}, with a predicted 5-year graft/patient survival "
        f"probability of {survival['5_year'] * 100:.1f}% (1-year: {survival['1_year'] * 100:.1f}%, "
        f"10-year: {survival['10_year'] * 100:.1f}%). The most influential factor identified by SHAP "
        f"attribution is {top}, {top_direction} the predicted risk. Additional contributing factors, "
        f"in order of magnitude, are listed in the feature attribution table. This output is generated "
        f"by an automated model trained on synthetic data and should be interpreted alongside clinical "
        f"judgment, not in place of it."
    )
    patient_report = (
        f"Based on the information provided, your predicted survival outlook is classified as "
        f"{risk_level.lower()}. Our model estimates a {survival['5_year'] * 100:.1f}% chance of survival "
        f"at 5 years after transplant. The factor that influenced this estimate the most was {top}. "
        f"Every patient is different, and this is just one tool among many your transplant team uses. "
        f"Please discuss what these numbers mean for your specific situation with your care team."
    )
    risk_summary = (
        f"{risk_level} — estimated {survival['5_year'] * 100:.1f}% 5-year survival probability, "
        f"most influenced by {top}."
    )
    return {"doctor_report": doctor_report, "patient_report": patient_report, "risk_summary": risk_summary, "context": context}


def generate_clinical_report(survival: dict, risk_level: str, shap_result: dict) -> dict:
    context = _build_context(survival, risk_level, shap_result)

    try:
        import ollama

        doctor_report = ollama.generate(
            model=OLLAMA_MODEL, system=_DOCTOR_SYSTEM, prompt=context,
            options={"temperature": 0.3},
        )["response"].strip()

        patient_report = ollama.generate(
            model=OLLAMA_MODEL, system=_PATIENT_SYSTEM, prompt=context,
            options={"temperature": 0.4},
        )["response"].strip()

        risk_summary = ollama.generate(
            model=OLLAMA_MODEL, system=_RISK_SUMMARY_SYSTEM, prompt=context,
            options={"temperature": 0.3},
        )["response"].strip()

        if not (doctor_report and patient_report and risk_summary):
            raise ValueError("Ollama returned an empty response.")

        return {"doctor_report": doctor_report, "patient_report": patient_report, "risk_summary": risk_summary}
    except Exception:
        # Ollama not running, model not pulled, network issue, etc. - never
        # let the result page break because the local LLM isn't available.
        fallback = _rule_based_reports(survival, risk_level, shap_result)
        fallback.pop("context", None)
        return fallback
