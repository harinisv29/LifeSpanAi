"""
Parses raw OCR text lines from a scanned transplant report into a
{feature_name: value} dict. Two passes:

1. Narrative pass (_extract_narrative) - handles free-text clinical
   phrasing like "54-year-old Male" or "history of hemodialysis for 3.5
   years", where the value isn't adjacent to one of the structured labels
   below. Runs first since some of these patterns (e.g. a mismatch total
   stated before "HLA mismatches") would otherwise be misread by the
   structured pass.
2. Structured label:value pass (the alias table below) - handles
   form/table-style reports like "HLA Mismatch: 3". Only fills fields the
   narrative pass didn't already find.

Designed to be tolerant of the messy spacing/punctuation OCR produces, not
to be a general clinical NLP system. Any field neither pass finds is simply
absent from the result; preprocess.build_feature_vector fills gaps with
clinical defaults.
"""
import re

from preprocess import FEATURE_SPECS

_NUMBER_RE = re.compile(r"(\d+\.?\d*)")

# --- Narrative pass: free-text phrasing not anchored to a structured label ---
_AGE_NARRATIVE_RE = re.compile(r"(\d+)\s*-?\s*years?[\s-]old")
_DIALYSIS_NARRATIVE_RE = re.compile(
    # "for" may be followed by filler words before the number - "for a
    # duration of 3.5 years", not just "for 3.5 years".
    r"(?:hemodialysis|peritoneal dialysis|dialysis)[^.\n]{0,40}?for[^.\n]{0,25}?(\d+\.?\d*)\s*years?"
    r"|(\d+\.?\d*)\s*years?[^.\n]{0,20}?(?:hemodialysis|dialysis)"
)
# "X out of Y" or "X/Y" fractional phrasing — tried FIRST to capture only the
# numerator before the plain-number patterns can accidentally grab the denominator.
# After:  "HLA Mismatch count of 1 out of 6"  → group(1) = 1
# Before: "1 out of 6 HLA mismatches"          → group(1) = 1
_HLA_FRACTION_AFTER_RE  = re.compile(r"hla\s+mismatch[^.\n]{0,50}?(\d+)\s*(?:out\s+of|/)\s*\d+")
_HLA_FRACTION_BEFORE_RE = re.compile(r"(\d+)\s*(?:out\s+of|/)\s*\d+[^.\n]{0,30}?hla\s+mismatch")
# Direct total stated after the label, e.g. "HLA Mismatch Count: 4 total".
_HLA_TOTAL_AFTER_RE = re.compile(r"hla\s+mismatch[^.\n:]{0,20}?:\s*(\d+)")
# Total stated before the label, e.g. "reveals 3 HLA mismatches".
# Double lookbehind guards against "/" (X/Y) and "of " (out of Y) denominators.
_HLA_TOTAL_BEFORE_RE = re.compile(r"(?<!/)(?<!of )(\d+)\s+(?:total\s+)?hla\s+mismatch")
# Per-locus breakdown in parentheses, e.g. "(A=1, B=2, DR=1)" - used as a
# fallback and summed, since OCR can drop/garble the total digit itself
# (seen in practice: "4 total" -> "total", "B=2" -> "Bz2"). Allow generous
# slack between "mismatch" and "(" since a label/colon/the word "total"
# commonly sits in between, and grab bare digits rather than requiring a
# literal "=" since OCR may misread the separator.
_HLA_SUBSCORES_RE = re.compile(r"hla\s+mismatch[^()\n]{0,40}\(([^)]*)\)")
_HLA_SUBSCORE_NUM_RE = re.compile(r"(\d+)")
_DONOR_TYPE_NARRATIVE_RE = re.compile(r"\b(deceased|living)\s+donor\b")
# A diagnosis mentioned in narrative history (e.g. "long-standing Type 2
# Diabetes Mellitus") implies the condition is present, even with no
# adjacent yes/no - discharge summaries state confirmed diagnoses, only
# using explicit negation language to rule something out.
_DIABETES_MENTION_RE = re.compile(r"diabet(?:es|ic)")
_DIABETES_NEGATION_RE = re.compile(
    r"(?:no|denies|without|negative\s+for|non-?diabetic|free\s+of)[^.\n]{0,20}?diabet(?:es|ic)"
    r"|diabet(?:es|ic)[^.\n]{0,10}?(?:ruled\s+out|denied)"
)


def _extract_narrative(text_lower: str, extracted: dict) -> None:
    """
    Fills fields from free-text narrative phrasing the structured alias pass
    below can't see, since it only looks at text immediately after a
    matched label. Only sets a key if not already present, so an explicit
    structured value found elsewhere always wins.
    """
    for match in _AGE_NARRATIVE_RE.finditer(text_lower):
        age = float(match.group(1))
        trailing = text_lower[match.end():match.end() + 30]
        if re.search(r"\bdonor\b", trailing):
            extracted.setdefault("donor_age", age)
            continue
        extracted.setdefault("recipient_age", age)
        if re.search(r"\bmale\b", trailing):
            extracted.setdefault("recipient_sex_male", 1.0)
        elif re.search(r"\bfemale\b", trailing):
            extracted.setdefault("recipient_sex_male", 0.0)

    if "dialysis_duration_years" not in extracted:
        match = _DIALYSIS_NARRATIVE_RE.search(text_lower)
        if match:
            extracted["dialysis_duration_years"] = float(match.group(1) or match.group(2))

    if "hla_mismatch" not in extracted:
        # Fraction format tried first — captures numerator before plain-number
        # patterns can accidentally grab the denominator.
        match = (_HLA_FRACTION_AFTER_RE.search(text_lower) or
                 _HLA_FRACTION_BEFORE_RE.search(text_lower))
        if match:
            extracted["hla_mismatch"] = float(match.group(1))
        else:
            match = _HLA_TOTAL_AFTER_RE.search(text_lower) or _HLA_TOTAL_BEFORE_RE.search(text_lower)
            if match:
                extracted["hla_mismatch"] = float(match.group(1))
            else:
                sub = _HLA_SUBSCORES_RE.search(text_lower)
                if sub:
                    content = sub.group(1)
                    # If the parenthetical is itself a fraction "(1 out of 6)",
                    # take only the numerator instead of summing both digits.
                    frac = re.match(r"\s*(\d+)\s*(?:out\s+of|/)\s*\d+\s*$", content)
                    if frac:
                        extracted["hla_mismatch"] = float(frac.group(1))
                    else:
                        nums = _HLA_SUBSCORE_NUM_RE.findall(content)
                        if nums:
                            extracted["hla_mismatch"] = float(sum(int(n) for n in nums))

    if "donor_type_living" not in extracted:
        match = _DONOR_TYPE_NARRATIVE_RE.search(text_lower)
        if match:
            extracted["donor_type_living"] = 1.0 if match.group(1) == "living" else 0.0

    if "recipient_diabetes" not in extracted and _DIABETES_MENTION_RE.search(text_lower):
        extracted["recipient_diabetes"] = 0.0 if _DIABETES_NEGATION_RE.search(text_lower) else 1.0

# Label aliases only - deliberately exclude words that double as a binary
# value indicator (e.g. "diabetic", "living"), since the alias match
# consumes that text and the value lookup only searches what comes *after*
# it. A label like "diabetes" followed by "non-diabetic" still works because
# "non-diabetic" comes after the label match, not inside it.
FEATURE_ALIASES = {
    "recipient_age": ["recipient age", "patient age"],
    "donor_age": ["donor age"],
    "recipient_bmi": ["recipient bmi", "body mass index", "bmi"],
    "dialysis_duration_years": ["dialysis duration", "time on dialysis", "dialysis years"],
    "hla_mismatch": ["hla mismatch", "hla mismatches"],
    "cold_ischemia_time_hours": ["cold ischemia time", "cold ischemia"],
    "donor_type_living": ["donor type"],
    "recipient_diabetes": ["recipient diabetes", "diabetes mellitus", "diabetes"],
    "panel_reactive_antibody": ["panel reactive antibody", "pra"],
    "delayed_graft_function": ["delayed graft function", "dgf"],
    "creatinine_at_discharge": ["creatinine at discharge", "discharge creatinine", "creatinine"],
    "recipient_sex_male": ["recipient sex", "gender", "sex"],
}

# A line matching a key's generic alias is ignored if it also mentions one
# of these - e.g. "Peak Pre-Transplant Creatinine: 8.4 mg/dL" shouldn't
# satisfy creatinine_at_discharge's bare "creatinine" alias, since it's a
# different (pre-transplant) reading, not the discharge value the model
# expects. Without this, whichever creatinine line happens to appear first
# in the report wins, regardless of which one is clinically correct.
ALIAS_EXCLUSIONS = {
    "creatinine_at_discharge": ["pre-transplant", "pretransplant", "pre transplant",
                                 "peak", "baseline", "preoperative", "pre-operative"],
}

# For binary fields, a report is more likely to spell out a word than write
# a bare 0/1. Checked before falling back to numeric extraction.
BINARY_TEXT_MAP = {
    "donor_type_living": {"living": 1, "deceased": 0},
    "recipient_diabetes": {"yes": 1, "no": 0, "diabetic": 1, "non-diabetic": 0, "nondiabetic": 0, "none": 0},
    "delayed_graft_function": {"yes": 1, "no": 0, "present": 1, "absent": 0},
    "recipient_sex_male": {"male": 1, "female": 0},
}


def _alias_regex(alias: str):
    # \b word-boundary matching, not a plain substring search, so a short
    # alias like "sex" doesn't false-match inside an unrelated OCR'd word.
    return re.compile(r"\b" + re.escape(alias) + r"\b")


def _find_alias_match(line_lower: str, aliases: list):
    best = None
    for alias in aliases:
        match = _alias_regex(alias).search(line_lower)
        if match and (best is None or len(alias) > len(best[1])):
            best = (match.start(), alias)
    return best


def _extract_value(key: str, window_lower: str):
    if key in BINARY_TEXT_MAP:
        # Longest matching keyword wins - "non-diabetic" must beat "diabetic"
        # since the hyphen creates a word boundary that lets \bdiabetic\b
        # match inside it too.
        best_word, best_value = None, None
        for word, value in BINARY_TEXT_MAP[key].items():
            if _alias_regex(word).search(window_lower):
                if best_word is None or len(word) > len(best_word):
                    best_word, best_value = word, value
        if best_word is not None:
            return best_value

    if key == "creatinine_at_discharge":
        # Require explicit mg/dL unit marker, or the number within 20 chars of
        # the alias end. Prevents grabbing a stray "1" from adjacent fields
        # like "Donor Type: 1" or "HLA Mismatch count of 1" on the same OCR line.
        mg_match = re.search(r"(\d+\.?\d*)\s*mg(?:/d[lL]?)?", window_lower)
        if mg_match:
            try:
                return float(mg_match.group(1))
            except ValueError:
                pass
        tight = window_lower[:20]
        num = _NUMBER_RE.search(tight)
        if num:
            try:
                return float(num.group(1))
            except ValueError:
                pass
        return None

    number_match = _NUMBER_RE.search(window_lower)
    if number_match:
        try:
            return float(number_match.group(1))
        except ValueError:
            return None
    return None


def extract_features(lines: list) -> dict:
    """
    Returns {feature_key: value} for every field recognized in the OCR'd
    text of a transplant report.
    """
    extracted = {}
    _extract_narrative(" ".join(lines).lower(), extracted)

    for raw_line in lines:
        line_lower = raw_line.lower()

        candidates = []
        for key, aliases in FEATURE_ALIASES.items():
            if key in extracted:
                continue
            match = _find_alias_match(line_lower, aliases)
            if match and any(excl in line_lower for excl in ALIAS_EXCLUSIONS.get(key, [])):
                continue
            if match:
                candidates.append((key, match[0], match[1]))

        if not candidates:
            continue

        # A reconstructed OCR row can contain more than one field/value pair.
        # Each candidate's value lives between its own alias and the next
        # candidate's alias (or end of line).
        candidates.sort(key=lambda c: c[1])

        for i, (key, start_idx, alias) in enumerate(candidates):
            window_end = candidates[i + 1][1] if i + 1 < len(candidates) else len(line_lower)
            window = line_lower[start_idx + len(alias):window_end]

            value = _extract_value(key, window)
            if value is not None:
                extracted[key] = value

    return extracted
