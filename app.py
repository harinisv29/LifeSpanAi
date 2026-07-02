"""
LifeSpan Predictor AI - Flask application entry point.

Pipeline per patient: drag-and-drop a scanned/photographed PDF transplant
report -> OCR text extraction -> field parsing -> preprocessing/scaling ->
DeepHit survival prediction (1/5/10-year probabilities) -> SHAP feature
attribution -> LLaMA (via Ollama) clinical report generation -> results
dashboard / PDF.
"""
import json
import logging
import os
import re
import traceback
import uuid
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

import explain
import feature_extractor
import llm
import model as deephit_model
import ocr
import utils
from model import ModelsNotTrainedError
from preprocess import FEATURE_ORDER, FEATURE_SPECS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PDF_DIR = os.path.join(REPORTS_DIR, "pdf_reports")
RESULT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
ALLOWED_UPLOAD_EXTENSIONS = {"pdf"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB - scanned report PDFs can be a few MB

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "lifespan-predictor-dev-secret")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

logging.basicConfig(level=logging.INFO)
logging.getLogger("shap").setLevel(logging.WARNING)  # shap's KernelExplainer is very chatty at INFO
logger = logging.getLogger("lifespan")


def valid_result_id(result_id: str) -> bool:
    return bool(RESULT_ID_RE.match(result_id))


def snapshot_path(result_id: str) -> str:
    return os.path.join(REPORTS_DIR, f"{result_id}.json")


def pdf_path(result_id: str) -> str:
    return os.path.join(PDF_DIR, f"{result_id}.pdf")


def save_snapshot(result_id: str, data: dict) -> None:
    with open(snapshot_path(result_id), "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_snapshot(result_id: str):
    path = snapshot_path(result_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_patient_file(file_storage) -> dict:
    """
    Runs OCR on a drag-and-dropped scanned/photographed transplant report
    PDF and extracts the known patient fields into a {feature_name: value}
    dict. Fields the OCR/parser couldn't find are simply absent -
    preprocess.build_feature_vector fills gaps with clinical defaults.
    """
    filename = file_storage.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload a .pdf file.")

    lines = ocr.extract_text_lines(file_storage.read())
    extracted = feature_extractor.extract_features(lines)

    if not extracted:
        raise ValueError(
            "Could not detect any recognizable patient fields in this report. "
            "Try a clearer photo/scan, or a different file."
        )
    return extracted


def build_result_record(result_id: str, raw_features: dict) -> dict:
    prediction = deephit_model.predict(raw_features)
    shap_result = explain.explain_patient(prediction["x_scaled"], raw_features)
    llm_report = llm.generate_clinical_report(prediction["survival"], prediction["risk_level"], shap_result)

    return {
        "result_id": result_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "patient_features": [
            {"key": key, "label": FEATURE_SPECS[key]["label"], "unit": FEATURE_SPECS[key]["unit"],
             "value": raw_features.get(key, FEATURE_SPECS[key]["default"]),
             "found": key in raw_features}
            for key in FEATURE_ORDER
        ],
        "survival": prediction["survival"],
        "risk_level": prediction["risk_level"],
        "concordance_index": prediction["concordance_index"],
        "shap": shap_result,
        "llm_report": llm_report,
    }


@app.route("/")
def index():
    return render_template("index.html", feature_specs=FEATURE_SPECS, feature_order=FEATURE_ORDER)


@app.route("/predict", methods=["POST"])
def predict():
    if "patient_file" not in request.files or request.files["patient_file"].filename == "":
        logger.warning("Rejected /predict: no file attached (form fields present: %s)", list(request.files.keys()))
        return jsonify({"error": "Please drag and drop a patient report PDF."}), 400

    upload = request.files["patient_file"]
    try:
        raw_features = parse_patient_file(upload)
    except ValueError as exc:
        logger.warning("Rejected /predict upload %r: %s (cause: %r)", upload.filename, exc, exc.__cause__)
        return jsonify({"error": str(exc)}), 400

    result_id = uuid.uuid4().hex
    try:
        record = build_result_record(result_id, raw_features)
        save_snapshot(result_id, record)
        return jsonify({"redirect": f"/results/{result_id}"})
    except ModelsNotTrainedError as exc:
        logger.warning("Models not trained: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.error("Unexpected error generating prediction:\n%s", traceback.format_exc())
        return jsonify({"error": "Something went wrong while analyzing this patient. Please try again."}), 500


@app.route("/results/<result_id>")
def results(result_id):
    if not valid_result_id(result_id):
        return render_template("index.html", feature_specs=FEATURE_SPECS, feature_order=FEATURE_ORDER,
                                error="Invalid result reference."), 400

    record = load_snapshot(result_id)
    if record is None:
        return render_template("index.html", feature_specs=FEATURE_SPECS, feature_order=FEATURE_ORDER,
                                error="Result not found or has expired. Please submit again."), 404

    return render_template("results.html", result=record)


@app.route("/download/<result_id>")
def download(result_id):
    if not valid_result_id(result_id):
        return jsonify({"error": "Invalid result reference."}), 400

    record = load_snapshot(result_id)
    if record is None:
        return jsonify({"error": "Result not found or has expired."}), 404

    output_path = pdf_path(result_id)
    if not os.path.exists(output_path):
        utils.generate_pdf(record, output_path)

    return send_file(output_path, as_attachment=True,
                      download_name=f"LifeSpanPredictor_Report_{result_id[:8]}.pdf")


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_exc):
    if request.path.startswith("/predict"):
        return jsonify({"error": "File is too large. Maximum upload size is 10 MB."}), 413
    return render_template("index.html", feature_specs=FEATURE_SPECS, feature_order=FEATURE_ORDER,
                            error="File is too large. Maximum upload size is 10 MB."), 413


@app.errorhandler(404)
def handle_not_found(_exc):
    return render_template("index.html", feature_specs=FEATURE_SPECS, feature_order=FEATURE_ORDER,
                            error="Page not found."), 404


@app.errorhandler(500)
def handle_server_error(_exc):
    logger.error("Unhandled server error:\n%s", traceback.format_exc())
    return render_template("index.html", feature_specs=FEATURE_SPECS, feature_order=FEATURE_ORDER,
                            error="An unexpected server error occurred."), 500


if __name__ == "__main__":
    USE_DEBUG = True

    if not USE_DEBUG or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        logger.info("Warming up OCR engine (first run can take ~20s)...")
        ocr.warmup()

        try:
            deephit_model.get_meta()
            logger.info("DeepHit model warmed up.")
        except ModelsNotTrainedError:
            logger.warning("Models not trained yet - run `python train.py` before submitting a patient.")

    app.run(debug=USE_DEBUG)
