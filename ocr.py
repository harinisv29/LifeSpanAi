"""
OCR pipeline: turns an uploaded, scanned/photographed PDF transplant report
into raw text lines for feature_extractor.py to parse.

Flow: rasterize PDF pages -> OpenCV preprocessing for contrast/noise ->
EasyOCR text extraction -> reconstruct table rows from text-box positions.
"""
import glob
import os
import shutil

import cv2
import numpy as np

_reader = None  # lazy-loaded singleton; EasyOCR model load is expensive
_poppler_resolved = False
_poppler_path = None  # cached result of _find_poppler_path(), None means "use PATH"


def _find_poppler_path():
    """
    pdf2image just shells out to Poppler's pdftoppm. If it's already on
    PATH, this returns None and pdf2image resolves it itself. Otherwise we
    look for the common winget install location, since on Windows a PATH
    update from an installer doesn't take effect in shells/processes that
    were already running.
    """
    global _poppler_resolved, _poppler_path
    if _poppler_resolved:
        return _poppler_path

    _poppler_resolved = True

    if shutil.which("pdftoppm"):
        return None

    candidates = glob.glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\oschwartz10612.Poppler*\poppler-*\Library\bin"
    ))
    for candidate in candidates:
        if os.path.exists(os.path.join(candidate, "pdftoppm.exe")):
            _poppler_path = candidate
            break

    return _poppler_path


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def warmup():
    """Forces EasyOCR's detection/recognition models to load now (~20s the
    first time), so a user's first upload isn't the one paying that cost."""
    _get_reader()


def _preprocess_image(image: np.ndarray) -> np.ndarray:
    """Grayscale + denoise + adaptive threshold to make printed report text crisper for OCR."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    return thresh


def _pdf_to_images(pdf_bytes: bytes) -> list:
    from pdf2image import convert_from_bytes
    # CPU-only EasyOCR's runtime scales with image area, so 200 DPI keeps
    # text legible while cutting pixel area (and OCR time) well below 300 DPI.
    pages = convert_from_bytes(pdf_bytes, dpi=200, poppler_path=_find_poppler_path())
    return [cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR) for page in pages]


def _group_into_rows(detections: list, y_tolerance: int = 12) -> list:
    """
    EasyOCR detects text box-by-box, so a single printed row like
    'HLA Mismatch   3' often comes back as two separate boxes. Cluster boxes
    by vertical center, then sort each cluster left to right, so the field
    label and its value end up on the same text line for feature_extractor's
    regex to match against.
    """
    items = []
    for bbox, text, _conf in detections:
        ys = [point[1] for point in bbox]
        xs = [point[0] for point in bbox]
        items.append({"y": sum(ys) / len(ys), "x": min(xs), "text": text})

    items.sort(key=lambda item: item["y"])

    rows = []
    for item in items:
        placed = False
        for row in rows:
            if abs(row["y"] - item["y"]) <= y_tolerance:
                row["items"].append(item)
                row["y"] = sum(i["y"] for i in row["items"]) / len(row["items"])
                placed = True
                break
        if not placed:
            rows.append({"y": item["y"], "items": [item]})

    lines = []
    for row in rows:
        row_items = sorted(row["items"], key=lambda i: i["x"])
        lines.append(" ".join(i["text"] for i in row_items))
    return lines


def extract_text_lines(pdf_bytes: bytes) -> list:
    """
    Run OCR on the uploaded PDF report's raw bytes and return a list of
    reconstructed text lines (strings). Raises ValueError for corrupt files
    so the caller can show a friendly error instead of a stack trace.
    """
    try:
        images = _pdf_to_images(pdf_bytes)
    except Exception as exc:
        raise ValueError(
            "Could not read this PDF. Make sure Poppler is installed and on PATH."
        ) from exc

    reader = _get_reader()
    lines = []
    for image in images:
        processed = _preprocess_image(image)
        detections = reader.readtext(processed, detail=1, paragraph=False)
        lines.extend(_group_into_rows(detections))

    if not lines:
        raise ValueError("No readable text was found in this file.")

    return lines
