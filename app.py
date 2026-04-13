"""
Medical OCR Pipeline — Streamlit App
-------------------------------------
Image → OCR (Vision LLM or Tesseract) → Extraction → Multi-LLM Validation

Run:
    streamlit run app.py
"""

import base64
import io
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from typing import List, Optional

import requests
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter

# ─────────────────────────────────────────────────────────────
# CONFIG CONSTANTS  (overridden at runtime from sidebar)
# ─────────────────────────────────────────────────────────────
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"

_VISION_CANDIDATES    = ["llava", "minicpm-v", "llava-llama3", "bakllava", "moondream", "llava-phi3"]
_PRIMARY_CANDIDATES   = ["mistral", "llama3.2", "llama3.1", "llama3", "phi3", "gemma2", "gemma", "llama2"]
_SECONDARY_CANDIDATES = ["llama3.2", "llama3.1", "llama3", "mistral", "phi3", "gemma2", "gemma", "llama2"]
_TERTIARY_CANDIDATES  = ["mixtral", "llama3.1:70b", "deepseek-r1", "qwen2.5", "mistral-large"]

REQUIRED_FIELDS     = ["patient_name", "patient_age", "doctor_name", "date", "medications", "diagnosis"]
ESCALATION_KEYWORDS = ["unclear", "illegible", "unknown", "ambiguous", "possibly",
                       "maybe", "n/a", "?", "not specified", "or ", "either"]
LOW_CONF  = 60
WARN_CONF = 75

# ─────────────────────────────────────────────────────────────
# TESSERACT AUTO-DETECT  (best effort — vision model is preferred)
# ─────────────────────────────────────────────────────────────
_TESSERACT_AVAILABLE = False
try:
    import pytesseract

    _TESS_CANDIDATES = [
        "tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
        "/usr/bin/tesseract",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for _c in _TESS_CANDIDATES:
        if shutil.which(_c) or __import__("pathlib").Path(_c).exists():
            pytesseract.pytesseract.tesseract_cmd = _c
            break
    _TESSERACT_AVAILABLE = True
except Exception:
    pass


# ─────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────
@dataclass
class Issue:
    level:   str
    field:   str
    message: str
    source:  str = "system"

    def to_dict(self):
        return {"level": self.level, "field": self.field,
                "message": self.message, "source": self.source}


@dataclass
class PipelineResult:
    stage:       str
    raw_ocr:     str   = ""
    ocr_method:  str   = ""
    extracted:   dict  = field(default_factory=dict)
    validated:   dict  = field(default_factory=dict)
    issues:      list  = field(default_factory=list)
    confidence:  float = 0.0
    llms_used:   list  = field(default_factory=list)
    duration_ms: float = 0.0
    escalated:   bool  = False

    def final_data(self):
        return self.validated if self.validated else self.extracted

    def to_dict(self):
        snippet = self.raw_ocr[:300] + "..." if len(self.raw_ocr) > 300 else self.raw_ocr
        return {
            "stage":       self.stage,
            "ocr_method":  self.ocr_method,
            "raw_ocr":     snippet,
            "extracted":   self.extracted,
            "validated":   self.validated,
            "issues":      [i.to_dict() if isinstance(i, Issue) else i for i in self.issues],
            "confidence":  round(self.confidence, 2),
            "llms_used":   self.llms_used,
            "duration_ms": round(self.duration_ms, 1),
            "escalated":   self.escalated,
        }


# ─────────────────────────────────────────────────────────────
# OLLAMA HELPERS
# ─────────────────────────────────────────────────────────────
def _ollama_url(host: str) -> str:
    return f"{host.rstrip('/')}/api/generate"

def _ollama_tags(host: str) -> str:
    return f"{host.rstrip('/')}/api/tags"


def available_models(host: str) -> List[str]:
    try:
        r = requests.get(_ollama_tags(host), timeout=5)
        r.raise_for_status()
        return [m["name"].split(":")[0] for m in r.json().get("models", [])]
    except Exception:
        return []


def pick_model(candidates: List[str], available: List[str]) -> Optional[str]:
    for c in candidates:
        if c in available:
            return c
    return None


def ollama_call(host: str, model: str, prompt: str,
                timeout: int = 180, image_bytes: Optional[bytes] = None) -> str:
    payload: dict = {
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {"temperature": 0.1, "num_predict": 2048},
    }
    if image_bytes:
        payload["images"] = [base64.b64encode(image_bytes).decode()]

    try:
        r = requests.post(_ollama_url(host), json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach Ollama at {host}. Run: ollama serve")
    except requests.exceptions.HTTPError as e:
        if r.status_code == 404:
            raise RuntimeError(f"Model [{model}] not found. Run: ollama pull {model}")
        raise RuntimeError(f"Ollama HTTP error: {e}")


def safe_json(text: str) -> dict:
    text = text.strip()
    cleaned = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    for attempt in [text, cleaned]:
        try:
            return json.loads(attempt)
        except Exception:
            pass
    m = re.search(r"\{[\s\S]+\}", text)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {}


# ─────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING  (PIL only — no cv2 dependency)
# ─────────────────────────────────────────────────────────────
def preprocess_pil(pil_image: Image.Image) -> Image.Image:
    import numpy as np
    import cv2

    img = np.array(pil_image.convert("RGB"))

    h, w = img.shape[:2]
    img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.fastNlMeansDenoising(gray, h=10)

    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    binary = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        19, 9
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return Image.fromarray(binary)

def is_handwritten(image: Image.Image) -> bool:
    import numpy as np
    import cv2

    gray = np.array(image.convert("L"))
    edges = cv2.Canny(gray, 50, 150)

    return edges.mean() > 15


# ─────────────────────────────────────────────────────────────
# OCR LAYER
# ─────────────────────────────────────────────────────────────
VISION_OCR_PROMPT = """\
You are a medical document transcription expert. Read EVERY piece of text visible \
in this image — including handwritten notes, stamps, headers, and printed text — \
and output a faithful verbatim transcription.

Rules:
- Preserve layout using newlines to separate sections.
- Do NOT interpret or summarise — transcribe exactly what you see.
- If something is partially illegible, write it as-is and add [illegible] in brackets.
- Include all numbers, dates, abbreviations, and dosage units exactly as written.
- Output ONLY the transcribed text, nothing else.
"""


def ocr_via_vision(host: str, vision_model: str, image_bytes: bytes) -> str:
    return ollama_call(host, vision_model, VISION_OCR_PROMPT,
                       timeout=120, image_bytes=image_bytes)


def ocr_via_tesseract(processed_img: Image.Image) -> str:
    if not _TESSERACT_AVAILABLE:
        raise RuntimeError("pytesseract/tesseract not available on this system.")

    return pytesseract.image_to_string(
        processed_img,
        config="--oem 3 --psm 4 -l eng --dpi 300"
    ).strip()


def run_ocr(host: str, vision_model: Optional[str],
            original_bytes: bytes, processed_img: Image.Image,
            log) -> tuple[str, str]:

    handwritten = is_handwritten(processed_img)
    log(f"🧠 Handwritten detected: {handwritten}")

    # Printed → Tesseract FIRST
    if not handwritten and _TESSERACT_AVAILABLE:
        try:
            log("🔤 Using Tesseract (printed priority)...")
            text = ocr_via_tesseract(processed_img)
            if len(text.strip()) > 20:
                return text, "tesseract_primary"
        except Exception as e:
            log(f"⚠️ Tesseract failed: {e}")

    # Handwritten → Vision
    if vision_model:
        try:
            log(f"👁️ Using Vision OCR ({vision_model})...")
            text = ocr_via_vision(host, vision_model, original_bytes)
            if len(text.strip()) > 20:
                return text, f"vision:{vision_model}"
        except Exception as e:
            log(f"⚠️ Vision failed: {e}")

    # Fallback
    if _TESSERACT_AVAILABLE:
        log("🔁 Fallback to Tesseract...")
        return ocr_via_tesseract(processed_img), "tesseract_fallback"

    raise RuntimeError("No OCR method available")

# ─────────────────────────────────────────────────────────────
# LLM PROMPTS
# ─────────────────────────────────────────────────────────────
EXTRACT_PROMPT = """\
You are a medical document parser. Extract structured data from the OCR text below.
Return ONLY valid raw JSON — no markdown, no backticks, no explanation.
Use UNKNOWN for missing or illegible fields.

Schema:
{
  "patient_name":   "<string>",
  "patient_age":    "<string>",
  "patient_gender": "<string>",
  "doctor_name":    "<string>",
  "date":           "<string>",
  "diagnosis":      "<string>",
  "medications": [
    {"name":"<string>","dosage":"<string>","frequency":"<string>","duration":"<string>"}
  ],
  "lab_values": {},
  "notes": "<string>"
}

OCR TEXT:
OCRTEXT_PLACEHOLDER
"""

VALIDATE_PROMPT = """\
You are a medical data validator. Review the extracted JSON below.
Return ONLY raw JSON — no markdown, no backticks.

Schema:
{
  "validated_data": {},
  "corrections":    [{"field":"<f>","issue":"<desc>","corrected_value":"<v>"}],
  "confidence":     0,
  "warnings":       ["<string>"],
  "errors":         ["<string>"]
}

Rules:
- Fix OCR corruption (e.g. 0→O, l→1 in context).
- Flag ambiguous dosages, conflicting data, missing critical fields.
- confidence is integer 0 (unusable) → 100 (perfect).

EXTRACTED JSON:
EXTRACTEDDATA_PLACEHOLDER
"""

DEEP_PROMPT = """\
You are a senior medical AI auditor. Perform a deep audit and return ONLY raw JSON — no markdown, no backticks.

Schema:
{
  "deep_validated_data": {},
  "resolved_issues":     ["<description>"],
  "remaining_issues":    ["<issues>"],
  "confidence_delta":    0,
  "escalation_required": false,
  "reasoning":           "<brief explanation>"
}

confidence_delta is integer from -50 to +50.

PRIMARY VALIDATOR OUTPUT:
PRIMARYDATA_PLACEHOLDER

ORIGINAL EXTRACTED DATA:
ORIGDATA_PLACEHOLDER
"""


# ─────────────────────────────────────────────────────────────
# ISSUE DETECTION & CONFIDENCE
# ─────────────────────────────────────────────────────────────
def detect_issues(extracted: dict, validation: dict) -> List[Issue]:
    issues: List[Issue] = []
    for f in REQUIRED_FIELDS:
        val = extracted.get(f)
        if not val or str(val).upper() in {"UNKNOWN", "N/A", "", "NONE"}:
            issues.append(Issue("error", f, "Required field missing or illegible"))
    for med in extracted.get("medications", []):
        dosage = str(med.get("dosage", "")).lower()
        if any(k in dosage for k in ESCALATION_KEYWORDS):
            issues.append(Issue("escalation", "medications.dosage",
                                f"Ambiguous dosage for {med.get('name','?')}: {med.get('dosage')}"))
        if med.get("name", "").upper() == "UNKNOWN":
            issues.append(Issue("error", "medications.name", "Medication name illegible"))
    for w in validation.get("warnings", []):
        issues.append(Issue("warning", "validation", w, source="llm"))
    for e in validation.get("errors", []):
        issues.append(Issue("error", "validation", e, source="llm"))
    for key, val in extracted.items():
        if isinstance(val, str) and any(k in val.lower() for k in ESCALATION_KEYWORDS):
            issues.append(Issue("escalation", key, f"Ambiguous value: {val}"))
    seen: set = set()
    deduped: List[Issue] = []
    for i in issues:
        sig = (i.level, i.field, i.message[:40])
        if sig not in seen:
            seen.add(sig)
            deduped.append(i)
    return deduped


def needs_escalation(issues: List[Issue], confidence: float) -> bool:
    return (
        sum(1 for i in issues if i.level == "escalation") > 0
        or sum(1 for i in issues if i.level == "error") >= 2
        or confidence < LOW_CONF
    )


def compute_confidence(extracted: dict, issues: List[Issue], llm_confidence: float) -> float:
    filled = sum(
        1 for f in REQUIRED_FIELDS
        if extracted.get(f) and str(extracted[f]).upper() not in {"UNKNOWN", "N/A", "", "NONE"}
    )
    completeness = (filled / len(REQUIRED_FIELDS)) * 40
    penalty = (
        sum(15 for i in issues if i.level == "error")
        + sum(5  for i in issues if i.level == "warning")
        + sum(8  for i in issues if i.level == "escalation")
    )
    score = completeness + max(0, 60 - penalty)
    return max(0.0, min(100.0, score * 0.5 + llm_confidence * 0.5))


# ─────────────────────────────────────────────────────────────
# PIPELINE STAGES  (all take explicit host + model args)
# ─────────────────────────────────────────────────────────────
def stage1_extraction(ocr_text: str, ocr_method: str,
                      host: str, primary: str, log) -> PipelineResult:
    t0 = time.time()
    log("🔵 Stage 1: Extracting via primary model…")
    r = PipelineResult(stage="1_extraction_only", raw_ocr=ocr_text, ocr_method=ocr_method)
    prompt = EXTRACT_PROMPT.replace("OCRTEXT_PLACEHOLDER", ocr_text)
    r.extracted = safe_json(ollama_call(host, primary, prompt))
    r.llms_used = [primary]
    issues = [
        Issue("error", f, "Field missing/illegible (no validation)")
        for f in REQUIRED_FIELDS
        if not r.extracted.get(f) or str(r.extracted.get(f, "")).upper() in {"UNKNOWN", "N/A", ""}
    ]
    r.issues = issues
    r.confidence = max(0, 100 - len([i for i in issues if i.level == "error"]) * 15)
    r.duration_ms = (time.time() - t0) * 1000
    log(f"✅ Stage 1 done — confidence {r.confidence:.0f}%")
    return r


def stage2_single_validation(ocr_text: str, ocr_method: str, extracted: dict,
                              host: str, primary: str, log) -> PipelineResult:
    t0 = time.time()
    log("🟡 Stage 2: Single-LLM validation…")
    r = PipelineResult(stage="2_single_llm_validation", raw_ocr=ocr_text, ocr_method=ocr_method)
    r.extracted = extracted
    r.llms_used = [primary]
    prompt = VALIDATE_PROMPT.replace("EXTRACTEDDATA_PLACEHOLDER", json.dumps(extracted, indent=2))
    val = safe_json(ollama_call(host, primary, prompt))
    r.validated = val.get("validated_data", extracted)
    r.issues = detect_issues(extracted, val)
    r.confidence = compute_confidence(extracted, r.issues, float(val.get("confidence", 50)))
    r.duration_ms = (time.time() - t0) * 1000
    log(f"✅ Stage 2 done — confidence {r.confidence:.0f}%")
    return r


def stage3_multi_validation(ocr_text: str, ocr_method: str, extracted: dict,
                             host: str, primary: str, available: List[str], log) -> PipelineResult:
    t0 = time.time()
    log("🟣 Stage 3: Multi-LLM validation…")
    r = PipelineResult(stage="3_multi_llm_validation", raw_ocr=ocr_text, ocr_method=ocr_method)
    r.extracted = extracted
    r.llms_used = [primary]

    prompt = VALIDATE_PROMPT.replace("EXTRACTEDDATA_PLACEHOLDER", json.dumps(extracted, indent=2))
    val = safe_json(ollama_call(host, primary, prompt))
    llm_conf = float(val.get("confidence", 50))
    issues = detect_issues(extracted, val)
    current_data = val.get("validated_data", extracted)

    if needs_escalation(issues, llm_conf):
        r.escalated = True
        # Pick a secondary model different from primary
        secondary = pick_model(
            [m for m in _SECONDARY_CANDIDATES if m != primary], available
        ) or primary
        if secondary not in r.llms_used:
            r.llms_used.append(secondary)
        log(f"⚠️ Escalating to secondary model: `{secondary}`")

        deep_prompt = (
            DEEP_PROMPT
            .replace("PRIMARYDATA_PLACEHOLDER", json.dumps(val, indent=2))
            .replace("ORIGDATA_PLACEHOLDER",    json.dumps(extracted, indent=2))
        )
        deep = safe_json(ollama_call(host, secondary, deep_prompt, timeout=240))
        llm_conf = min(100, max(0, llm_conf + float(deep.get("confidence_delta", 0))))
        if deep.get("deep_validated_data"):
            current_data = deep["deep_validated_data"]
        for res in deep.get("resolved_issues", []):
            issues.append(Issue("warning", "deep_validation", f"RESOLVED: {res}", source=secondary))
        for rem in deep.get("remaining_issues", []):
            issues.append(Issue("error", "deep_validation", f"UNRESOLVED: {rem}", source=secondary))

        if deep.get("escalation_required"):
            tertiary = pick_model(
                [m for m in _TERTIARY_CANDIDATES if m not in r.llms_used], available
            )
            if tertiary:
                r.llms_used.append(tertiary)
                log(f"🔴 Further escalation to: `{tertiary}`")
                tv_prompt = VALIDATE_PROMPT.replace(
                    "EXTRACTEDDATA_PLACEHOLDER", json.dumps(current_data, indent=2)
                )
                tv = safe_json(ollama_call(host, tertiary, tv_prompt))
                llm_conf = (llm_conf + float(tv.get("confidence", llm_conf))) / 2
                if tv.get("validated_data"):
                    current_data = tv["validated_data"]

    r.validated = current_data
    r.issues = issues
    r.confidence = compute_confidence(current_data, issues, llm_conf)
    r.duration_ms = (time.time() - t0) * 1000
    log(f"✅ Stage 3 done — confidence {r.confidence:.0f}% | escalated: {r.escalated}")
    return r


# ─────────────────────────────────────────────────────────────
# STREAMLIT UI HELPERS
# ─────────────────────────────────────────────────────────────
def conf_badge(c: float) -> str:
    if c >= 80:
        return f"🟢 **{c:.1f}%**"
    elif c >= 60:
        return f"🟡 **{c:.1f}%**"
    return f"🔴 **{c:.1f}%**"


def render_issues_table(issues: list) -> None:
    if not issues:
        st.success("No issues detected.")
        return
    rows = []
    for i in issues:
        if isinstance(i, Issue):
            icon = {"error": "🔴", "warning": "🟡", "escalation": "🟣"}.get(i.level, "⚪")
            rows.append({"Level": f"{icon} {i.level.upper()}",
                         "Field": i.field, "Message": i.message, "Source": i.source})
    if rows:
        st.table(rows)


def render_stage_card(label: str, result: PipelineResult) -> None:
    with st.container(border=True):
        st.markdown(f"### {label}")
        st.markdown(f"**Confidence:** {conf_badge(result.confidence)}")
        st.markdown(f"**OCR Method:** `{result.ocr_method}`")
        st.markdown(f"**Models Used:** `{', '.join(result.llms_used)}`")
        st.markdown(f"**Escalated:** {'⚠️ Yes' if result.escalated else '✅ No'}")
        st.markdown(f"**Duration:** `{result.duration_ms:.0f} ms`")
        errors   = sum(1 for i in result.issues if isinstance(i, Issue) and i.level == "error")
        warnings = sum(1 for i in result.issues if isinstance(i, Issue) and i.level == "warning")
        escals   = sum(1 for i in result.issues if isinstance(i, Issue) and i.level == "escalation")
        c1, c2, c3 = st.columns(3)
        c1.metric("Errors",      errors)
        c2.metric("Warnings",    warnings)
        c3.metric("Escalations", escals)
        with st.expander("Issues Detail"):
            render_issues_table(result.issues)
        with st.expander("Extracted / Validated JSON"):
            st.json(result.final_data())


# ─────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical OCR Pipeline",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Medical OCR Pipeline — Multi-LLM Verification")
st.caption("Image → OCR (Vision LLM or Tesseract) → Extraction → Single LLM → Multi-LLM Escalation → Download")

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    ollama_host = st.text_input("Ollama Host", value=DEFAULT_OLLAMA_HOST)
    st.divider()
    run_stage1 = st.checkbox("Run Stage 1: Extraction",            value=True)
    run_stage2 = st.checkbox("Run Stage 2: Single-LLM Validation", value=True)
    run_stage3 = st.checkbox("Run Stage 3: Multi-LLM Validation",  value=True)
    st.divider()
    st.info("Requires Ollama running locally.\nFor handwriting, pull a vision model:\n`ollama pull llava`")

# Discover models with the current host value
models_available = available_models(ollama_host)

with st.sidebar:
    st.divider()
    st.subheader("🔌 Ollama Status")
    if models_available:
        st.success(f"Connected — {len(models_available)} model(s)")
        for m in models_available:
            st.markdown(f"- `{m}`")
    else:
        st.error("Cannot reach Ollama.\nRun: `ollama serve`")

    st.divider()
    st.subheader("🖥️ OCR Status")
    vision_model = pick_model(_VISION_CANDIDATES, models_available)
    if vision_model:
        st.success(f"Vision OCR: `{vision_model}`")
    else:
        st.warning("No vision model found.\nHandwriting may be inaccurate.\n`ollama pull llava`")
    if _TESSERACT_AVAILABLE:
        st.info("Tesseract: available (fallback)")
    else:
        st.warning("Tesseract: not found")

# Resolve primary model
primary_model = pick_model(_PRIMARY_CANDIDATES, models_available)

# ── File Upload ───────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload Prescription / Medical Document Image",
    type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
)

if not uploaded:
    st.info("Upload an image to begin the pipeline.")
    st.stop()

raw_bytes = uploaded.read()
pil_image = Image.open(io.BytesIO(raw_bytes))

col_orig, col_proc = st.columns(2)
with col_orig:
    st.subheader("📷 Original")
    st.image(pil_image, use_container_width=True)

processed_img = preprocess_pil(pil_image)

with col_proc:
    st.subheader("🔧 Preprocessed (Tesseract input)")
    st.image(processed_img, use_container_width=True)

st.divider()

# ── Guard: need at least one OCR method ─────────────────────
if not vision_model and not _TESSERACT_AVAILABLE:
    st.error("No OCR method available. Pull a vision model (`ollama pull llava`) or install Tesseract.")
    st.stop()

if not models_available:
    st.error("Ollama is not running — cannot proceed with LLM stages.")
    st.stop()

if not primary_model:
    st.error("No supported text LLM found. Try: `ollama pull mistral`")
    st.stop()

# ── Run button ───────────────────────────────────────────────
if st.button("▶️ Run Pipeline", type="primary", use_container_width=True):
    log_box = st.empty()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        log_lines.append(msg)
        log_box.markdown("\n\n".join(log_lines))

    results: dict[str, PipelineResult] = {}

    # ── OCR ──────────────────────────────────────────────────
    with st.spinner("Running OCR…"):
        try:
            ocr_text, ocr_method = run_ocr(
                ollama_host, vision_model, raw_bytes, processed_img, log
            )
        except RuntimeError as e:
            st.error(f"OCR failed: {e}")
            st.stop()

    with st.expander("📝 Raw OCR Output"):
        st.text_area("OCR Text", ocr_text, height=180, label_visibility="collapsed")
    st.caption(f"OCR method: `{ocr_method}`")

    # ── Stage 1 ──────────────────────────────────────────────
    if run_stage1:
        with st.spinner("Stage 1: Extracting…"):
            r1 = stage1_extraction(ocr_text, ocr_method, ollama_host, primary_model, log)
            results["stage_1"] = r1
    else:
        st.warning("Stage 1 skipped.")

    if "stage_1" not in results:
        st.error("Stage 1 is required for further stages.")
        st.stop()

    extracted = results["stage_1"].extracted

    # ── Stage 2 ──────────────────────────────────────────────
    if run_stage2:
        with st.spinner("Stage 2: Validating…"):
            r2 = stage2_single_validation(
                ocr_text, ocr_method, extracted, ollama_host, primary_model, log
            )
            results["stage_2"] = r2

    # ── Stage 3 ──────────────────────────────────────────────
    if run_stage3:
        with st.spinner("Stage 3: Multi-LLM validation…"):
            r3 = stage3_multi_validation(
                ocr_text, ocr_method, extracted, ollama_host, primary_model, models_available, log
            )
            results["stage_3"] = r3

    log_box.empty()
    st.success("Pipeline complete!")
    st.divider()

    # ── Stage Cards ──────────────────────────────────────────
    st.subheader("📊 Stage Comparison")
    labels = {
        "stage_1": "Stage 1 — Extraction",
        "stage_2": "Stage 2 — Single LLM",
        "stage_3": "Stage 3 — Multi LLM",
    }
    cols = st.columns(len(results))
    for col, (key, res) in zip(cols, results.items()):
        with col:
            render_stage_card(labels[key], res)

    # ── Best result ──────────────────────────────────────────
    best_key    = max(results, key=lambda k: results[k].confidence)
    best_result = results[best_key]
    st.divider()
    st.subheader(f"✅ Best Result: {labels[best_key]}")
    st.markdown(
        f"Confidence: {conf_badge(best_result.confidence)} | "
        f"OCR: `{best_result.ocr_method}` | "
        f"Models: `{', '.join(best_result.llms_used)}`"
    )
    st.json(best_result.final_data())

    # ── Downloads ────────────────────────────────────────────
    st.divider()
    st.subheader("⬇️ Download Results")

    full_output = {k: v.to_dict() for k, v in results.items()}
    full_output["_meta"] = {
        "best_stage":      best_key,
        "best_confidence": round(best_result.confidence, 2),
        "best_data":       best_result.final_data(),
        "ocr_text":        ocr_text,
        "ocr_method":      ocr_method,
        "models_used":     list({m for r in results.values() for m in r.llms_used}),
    }

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        label="📥 Full Pipeline Report (JSON)",
        data=json.dumps(full_output, indent=2).encode("utf-8"),
        file_name="ocr_pipeline_report.json",
        mime="application/json",
        use_container_width=True,
    )
    d2.download_button(
        label="📥 Best Result Only (JSON)",
        data=json.dumps(best_result.final_data(), indent=2).encode("utf-8"),
        file_name="verified_prescription.json",
        mime="application/json",
        use_container_width=True,
    )
    d3.download_button(
        label="📥 Raw OCR Text (.txt)",
        data=ocr_text.encode("utf-8"),
        file_name="ocr_output.txt",
        mime="text/plain",
        use_container_width=True,
    )