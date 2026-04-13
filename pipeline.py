"""
Medical OCR Pipeline — Ollama Vision + Tesseract fallback
----------------------------------------------------------
Handles printed AND handwritten documents.

Priority for OCR:
  1. Ollama vision model (llava / minicpm-v / llava-llama3 / bakllava)
     — best for handwriting and mixed layouts
  2. Tesseract (fallback when no vision model is available)

LLM pipeline:
  Stage 1 — Extraction only  (PRIMARY_MODEL)
  Stage 2 — Extraction + single validation  (PRIMARY_MODEL x2)
  Stage 3 — Extraction + multi-LLM validation  (PRIMARY + SECONDARY + optional TERTIARY)

Run:
    python pipeline.py <image_path>
    python pipeline.py <image_path> --stage 2        # run only up to stage 2
    python pipeline.py <image_path> --model mistral  # override primary model
"""

import base64, json, re, shutil, sys, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2
import requests
from PIL import Image, ImageEnhance, ImageFilter
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# ── Tesseract auto-detection ─────────────────────────────────────────────────
try:
    import pytesseract

    _TESS_CANDIDATES = [
        # Linux / Mac (in $PATH)
        "tesseract",
        # Common macOS Homebrew paths
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
        # Common Linux paths
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        # Windows
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for _cand in _TESS_CANDIDATES:
        if shutil.which(_cand) or Path(_cand).exists():
            pytesseract.pytesseract.tesseract_cmd = _cand
            break
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

# ── Ollama config ─────────────────────────────────────────────────────────────
OLLAMA_URL  = "http://127.0.0.1:11434/api/generate"
OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"

# Ranked preference lists — first available model wins
_VISION_CANDIDATES   = ["llava", "minicpm-v", "llava-llama3", "bakllava", "moondream", "llava-phi3"]
_PRIMARY_CANDIDATES  = ["mistral", "llama3.2", "llama3.1", "llama3", "llama2", "phi3", "gemma2", "gemma"]
_SECONDARY_CANDIDATES = ["llama3.2", "llama3.1", "llama3", "mistral", "phi3", "gemma2", "gemma", "llama2"]
_TERTIARY_CANDIDATES  = ["mixtral", "llama3.1:70b", "deepseek-r1", "qwen2.5", "mistral-large"]

REQUIRED_FIELDS = [
    "patient_name", "patient_age", "doctor_name",
    "date", "medications", "diagnosis",
]
ESCALATION_KEYWORDS = [
    "unclear", "illegible", "unknown", "ambiguous",
    "possibly", "maybe", "n/a", "?", "not specified", "or ", "either",
]
LOW_CONF  = 60
WARN_CONF = 75

console = Console()


# ── Data structures ───────────────────────────────────────────────────────────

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


# ── Ollama helpers ────────────────────────────────────────────────────────────

def available_models() -> List[str]:
    """Return list of model base-names available in the local Ollama instance."""
    try:
        r = requests.get(OLLAMA_TAGS, timeout=5)
        r.raise_for_status()
        return [m["name"].split(":")[0] for m in r.json().get("models", [])]
    except Exception:
        return []


def pick_model(candidates: List[str], available: List[str]) -> Optional[str]:
    """Return the first candidate that is in the available list, or None."""
    for c in candidates:
        if c in available:
            return c
    return None


def ollama_call(model: str, prompt: str, timeout: int = 180,
                image_path: Optional[str] = None) -> str:
    """
    Call Ollama generate endpoint.
    If image_path is provided, the image is base64-encoded and sent for vision.
    """
    payload: dict = {
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {"temperature": 0.1, "num_predict": 2048},
    }
    if image_path:
        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        payload["images"] = [b64]

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA_URL}. Run: ollama serve")
    except requests.exceptions.HTTPError as e:
        if r.status_code == 404:
            raise RuntimeError(f"Model [{model}] not found. Run: ollama pull {model}")
        raise RuntimeError(f"Ollama HTTP error: {e}")


def safe_json(text: str) -> dict:
    """Best-effort JSON extraction from a (possibly noisy) LLM response."""
    text = text.strip()
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    for attempt in [text, cleaned]:
        try:
            return json.loads(attempt)
        except Exception:
            pass
    # Find the outermost {...} block
    m = re.search(r"\{[\s\S]+\}", text)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {}


# ── OCR layer ─────────────────────────────────────────────────────────────────

def preprocess_image(path: str) -> Image.Image:
    """
    High-quality grayscale preprocessing pipeline for OCR (printed & handwritten):

      1. 2× upscale FIRST  — preserves fine pen strokes before any filtering
      2. Luminosity-weighted grayscale  — 0.299R + 0.587G + 0.114B
      3. CLAHE  — fixes uneven local contrast / lighting gradients
      4. NL-Means denoising  — removes sensor/scan noise before thresholding
      5. Unsharp mask  — sharpens edges without blowing contrast
      6. Adaptive Gaussian threshold  — handles locally dark/light regions
      7. Morphological close  — closes tiny gaps in thin characters
    """
    pil_image = Image.open(path)

    # 1. Upscale 2× with LANCZOS
    w, h = pil_image.size
    pil_up = pil_image.resize((w * 2, h * 2), Image.LANCZOS)

    # 2. Luminosity-weighted grayscale
    arr_rgb = np.array(pil_up.convert("RGB"), dtype=np.float32)
    gray = (0.299 * arr_rgb[:, :, 0]
            + 0.587 * arr_rgb[:, :, 1]
            + 0.114 * arr_rgb[:, :, 2]).astype(np.uint8)

    # 3. CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # 4. Non-local means denoising
    gray = cv2.fastNlMeansDenoising(gray, h=10,
                                    templateWindowSize=7,
                                    searchWindowSize=21)

    # 5. Unsharp mask
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    # 6. Adaptive Gaussian threshold
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=19, C=9,
    )

    # 7. Morphological close — repair tiny character gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return Image.fromarray(binary, mode="L")

def is_handwritten(image_path: str) -> bool:
    import numpy as np
    import cv2
    from PIL import Image

    img = Image.open(image_path).convert("L")
    gray = np.array(img)

    edges = cv2.Canny(gray, 50, 150)
    return edges.mean() > 15

def ocr_tesseract(image_path: str) -> str:
    if not TESSERACT_AVAILABLE:
        raise RuntimeError("pytesseract not installed or tesseract binary not found.")
    img = preprocess_image(image_path)

    text = pytesseract.image_to_string(
        img,
        config="--oem 3 --psm 4 -l eng --dpi 300"
    )

    return text.strip()


VISION_OCR_PROMPT = """\
You are a medical document transcription expert. Your task is to read EVERY piece of \
text visible in this image — including handwritten notes, stamps, headers, \
and printed text — and output a faithful verbatim transcription.

Rules:
- Preserve layout as much as possible (use newlines to separate sections).
- Do NOT interpret or summarise — just transcribe exactly what you see.
- If something is partially illegible, write it as-is and add [illegible] in brackets.
- Include all numbers, dates, abbreviations, and dosage units exactly as written.
- Output ONLY the transcribed text, nothing else.
"""


def ocr_vision(image_path: str, vision_model: str) -> str:
    """Extract text via Ollama vision model (best for handwriting)."""
    console.log(f"[cyan]  -> Vision OCR via {vision_model}")
    return ollama_call(vision_model, VISION_OCR_PROMPT, timeout=120, image_path=image_path)


def run_ocr(image_path: str, vision_model: Optional[str]) -> tuple[str, str]:

    handwritten = is_handwritten(image_path)
    console.log(f"[cyan]  -> Handwritten detected: {handwritten}")

    # Printed → Tesseract FIRST
    if not handwritten and TESSERACT_AVAILABLE:
        try:
            console.log("[cyan]  -> Using Tesseract (printed priority)")
            text = ocr_tesseract(image_path)
            if text and len(text.strip()) > 20:
                return text.strip(), "tesseract_primary"
        except Exception as e:
            console.log(f"[yellow]  Tesseract failed ({e})")

    # Handwritten → Vision
    if vision_model:
        try:
            console.log(f"[cyan]  -> Vision OCR via {vision_model}")
            text = ocr_vision(image_path, vision_model)
            if text and len(text.strip()) > 20:
                return text.strip(), f"ollama_vision:{vision_model}"
        except Exception as e:
            console.log(f"[yellow]  Vision OCR failed ({e})")

    # Fallback
    if TESSERACT_AVAILABLE:
        console.log("[yellow]  Falling back to Tesseract...")
        return ocr_tesseract(image_path), "tesseract_fallback"

    raise RuntimeError("No OCR method succeeded.")

# ── LLM prompts ───────────────────────────────────────────────────────────────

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


# ── LLM calls ─────────────────────────────────────────────────────────────────

def llm_extract(ocr: str, primary: str) -> dict:
    console.log(f"[cyan]  -> Extraction via {primary}")
    prompt = EXTRACT_PROMPT.replace("OCRTEXT_PLACEHOLDER", ocr)
    return safe_json(ollama_call(primary, prompt))


def single_validate(extracted: dict, model: str) -> dict:
    console.log(f"[yellow]  -> Primary validation via {model}")
    prompt = VALIDATE_PROMPT.replace(
        "EXTRACTEDDATA_PLACEHOLDER", json.dumps(extracted, indent=2)
    )
    return safe_json(ollama_call(model, prompt))


def deep_validate(extracted: dict, primary_result: dict, model: str) -> dict:
    console.log(f"[magenta]  -> Deep validation via {model} (escalated)")
    prompt = (
        DEEP_PROMPT
        .replace("PRIMARYDATA_PLACEHOLDER", json.dumps(primary_result, indent=2))
        .replace("ORIGDATA_PLACEHOLDER",    json.dumps(extracted, indent=2))
    )
    return safe_json(ollama_call(model, prompt, timeout=240))


# ── Issue detection & scoring ─────────────────────────────────────────────────

def detect_issues(extracted: dict, validation: dict) -> List[Issue]:
    issues: List[Issue] = []

    for f in REQUIRED_FIELDS:
        val = extracted.get(f)
        if not val or str(val).upper() in {"UNKNOWN", "N/A", "", "NONE"}:
            issues.append(Issue("error", f, "Required field missing or illegible"))

    for med in extracted.get("medications", []):
        dosage = str(med.get("dosage", "")).lower()
        if any(k in dosage for k in ESCALATION_KEYWORDS):
            issues.append(Issue(
                "escalation", "medications.dosage",
                f"Ambiguous dosage for {med.get('name','?')}: {med.get('dosage')}",
            ))
        if med.get("name", "").upper() == "UNKNOWN":
            issues.append(Issue("error", "medications.name", "Medication name illegible"))

    for w in validation.get("warnings", []):
        issues.append(Issue("warning", "validation", w, source="llm"))
    for e in validation.get("errors", []):
        issues.append(Issue("error", "validation", e, source="llm"))

    for key, val in extracted.items():
        if isinstance(val, str) and any(k in val.lower() for k in ESCALATION_KEYWORDS):
            issues.append(Issue("escalation", key, f"Ambiguous value: {val}"))

    # Deduplicate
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


# ── Pipeline stages ───────────────────────────────────────────────────────────

def stage_extraction_only(ocr: str, ocr_method: str, primary: str) -> PipelineResult:
    t0 = time.time()
    r = PipelineResult(stage="1_extraction_only", raw_ocr=ocr, ocr_method=ocr_method)
    r.extracted = llm_extract(ocr, primary)
    r.llms_used = [primary]
    issues = [
        Issue("error", f, "Field missing/illegible (no validation)")
        for f in REQUIRED_FIELDS
        if not r.extracted.get(f) or str(r.extracted.get(f, "")).upper() in {"UNKNOWN", "N/A", ""}
    ]
    r.issues = issues
    r.confidence = max(0, 100 - len([i for i in issues if i.level == "error"]) * 15)
    r.duration_ms = (time.time() - t0) * 1000
    return r


def stage_single_validation(
    ocr: str, ocr_method: str, extracted: dict, primary: str
) -> PipelineResult:
    t0 = time.time()
    r = PipelineResult(stage="2_single_llm_validation", raw_ocr=ocr, ocr_method=ocr_method)
    r.extracted = extracted
    r.llms_used = [primary]
    val = single_validate(extracted, primary)
    r.validated = val.get("validated_data", extracted)
    r.issues = detect_issues(extracted, val)
    r.confidence = compute_confidence(extracted, r.issues, float(val.get("confidence", 50)))
    r.duration_ms = (time.time() - t0) * 1000
    return r


def stage_multi_validation(
    ocr: str, ocr_method: str, extracted: dict,
    primary: str, available: List[str],
) -> PipelineResult:
    t0 = time.time()
    r = PipelineResult(stage="3_multi_llm_validation", raw_ocr=ocr, ocr_method=ocr_method)
    r.extracted = extracted
    r.llms_used = [primary]

    val = single_validate(extracted, primary)
    llm_conf = float(val.get("confidence", 50))
    issues = detect_issues(extracted, val)
    current_data = val.get("validated_data", extracted)

    if needs_escalation(issues, llm_conf):
        r.escalated = True
        # Pick secondary — must differ from primary
        secondary = pick_model(
            [m for m in _SECONDARY_CANDIDATES if m != primary], available
        ) or primary
        if secondary not in r.llms_used:
            r.llms_used.append(secondary)

        deep = deep_validate(extracted, val, secondary)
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
                tv = single_validate(current_data, tertiary)
                llm_conf = (llm_conf + float(tv.get("confidence", llm_conf))) / 2
                if tv.get("validated_data"):
                    current_data = tv["validated_data"]

    r.validated = current_data
    r.issues = issues
    r.confidence = compute_confidence(current_data, issues, llm_conf)
    r.duration_ms = (time.time() - t0) * 1000
    return r


# ── Rich display helpers ──────────────────────────────────────────────────────

def color_conf(c: float) -> str:
    if c >= 80:
        return f"[bold green]{c:.1f}[/bold green]"
    if c >= 60:
        return f"[bold yellow]{c:.1f}[/bold yellow]"
    return f"[bold red]{c:.1f}[/bold red]"


def print_comparison(r1: PipelineResult, r2: PipelineResult, r3: PipelineResult) -> None:
    console.print()
    console.rule("[bold cyan]PIPELINE COMPARISON")
    t = Table(box=box.DOUBLE_EDGE, show_header=True, header_style="bold white on dark_blue")
    t.add_column("Metric",              style="bold", width=28)
    t.add_column("Stage 1: Extraction", justify="center", width=22)
    t.add_column("Stage 2: +Single LLM", justify="center", width=22)
    t.add_column("Stage 3: +Multi LLM",  justify="center", width=22)

    def ic(r, level):
        return str(sum(1 for i in r.issues if isinstance(i, Issue) and i.level == level))

    best_idx = [r1.confidence, r2.confidence, r3.confidence].index(
        max(r1.confidence, r2.confidence, r3.confidence)
    )
    t.add_row("OCR Method",      r1.ocr_method, r2.ocr_method, r3.ocr_method)
    t.add_row("Confidence Score",color_conf(r1.confidence), color_conf(r2.confidence), color_conf(r3.confidence))
    t.add_row("Errors",          f"[red]{ic(r1,'error')}[/red]",       f"[red]{ic(r2,'error')}[/red]",       f"[red]{ic(r3,'error')}[/red]")
    t.add_row("Warnings",        f"[yellow]{ic(r1,'warning')}[/yellow]",f"[yellow]{ic(r2,'warning')}[/yellow]",f"[yellow]{ic(r3,'warning')}[/yellow]")
    t.add_row("Escalations",     f"[magenta]{ic(r1,'escalation')}[/magenta]",f"[magenta]{ic(r2,'escalation')}[/magenta]",f"[magenta]{ic(r3,'escalation')}[/magenta]")
    t.add_row("Models Used",     ", ".join(r1.llms_used), ", ".join(r2.llms_used), ", ".join(r3.llms_used))
    t.add_row("Escalated?",      str(r1.escalated), str(r2.escalated),
              f"[bold magenta]{r3.escalated}[/bold magenta]" if r3.escalated else str(r3.escalated))
    t.add_row("Duration (ms)",   str(round(r1.duration_ms)), str(round(r2.duration_ms)), str(round(r3.duration_ms)))
    t.add_row("Best Stage",
              "[bold green]WINNER[/bold green]" if best_idx == 0 else "",
              "[bold green]WINNER[/bold green]" if best_idx == 1 else "",
              "[bold green]WINNER[/bold green]" if best_idx == 2 else "")
    console.print(t)
    console.print()


def print_issues(result: PipelineResult) -> None:
    if not result.issues:
        return
    t = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    t.add_column("Level",   width=12)
    t.add_column("Field",   width=22)
    t.add_column("Message", width=52)
    t.add_column("Source",  width=14)
    colors = {"error": "red", "warning": "yellow", "escalation": "magenta"}
    for i in result.issues:
        if isinstance(i, Issue):
            c = colors.get(i.level, "white")
            t.add_row(f"[{c}]{i.level.upper()}[/{c}]", i.field, i.message, i.source)
    console.print(t)


def print_final_output(result: PipelineResult) -> None:
    console.rule("[bold green]FINAL VERIFIED OUTPUT")
    data = result.validated if result.validated else result.extracted
    console.print_json(json.dumps(data, indent=2))
    console.print(f"  OCR Method : [cyan]{result.ocr_method}")
    console.print(f"  Confidence : {color_conf(result.confidence)}")
    console.print(f"  Models used: [cyan]{', '.join(result.llms_used)}")
    console.print(f"  Escalated  : [magenta]{result.escalated}")
    console.print(f"  Duration   : [dim]{result.duration_ms:.0f} ms")
    if result.issues:
        console.print("[bold]Issues detected:")
        print_issues(result)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Medical OCR + Multi-LLM Pipeline")
    parser.add_argument("image_path", help="Path to image (JPG, PNG, TIFF, etc.)")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], default=3,
                        help="Run up to this stage (default: 3)")
    parser.add_argument("--model", default=None,
                        help="Override primary extraction model")
    args = parser.parse_args()

    console.rule("[bold cyan]OCR → Extraction → Multi-LLM Validation Pipeline")

    image_path = args.image_path
    if not Path(image_path).exists():
        console.print(f"[bold red]Image not found: {image_path}")
        sys.exit(1)

    # ── Discover Ollama models ────────────────────────────────────────────────
    available = available_models()
    console.print(f"[dim]Available Ollama models: {available or ['(none — is ollama running?)']}")

    if not available:
        console.print("[bold red]No Ollama models found. Run: ollama serve && ollama pull mistral")
        if not TESSERACT_AVAILABLE:
            console.print("[bold red]Tesseract also unavailable. Cannot proceed.")
            sys.exit(1)
        console.print("[yellow]Continuing with Tesseract OCR only (no LLM extraction).")

    # Pick models
    vision_model  = pick_model(_VISION_CANDIDATES, available)
    primary_model = args.model or pick_model(_PRIMARY_CANDIDATES, available)

    if vision_model:
        console.print(f"[green]Vision model for OCR: {vision_model}")
    else:
        console.print("[yellow]No vision model found — using Tesseract (install llava for better handwriting support)")

    if primary_model:
        console.print(f"[green]Primary LLM: {primary_model}")
    else:
        console.print("[bold red]No text LLM found. Pull one: ollama pull mistral")
        sys.exit(1)

    # ── OCR ───────────────────────────────────────────────────────────────────
    console.print()
    console.rule("Step 1: OCR")
    try:
        ocr_text, ocr_method = run_ocr(image_path, vision_model)
    except RuntimeError as e:
        console.print(f"[bold red]OCR failed: {e}")
        sys.exit(1)

    console.print(f"[dim]OCR method: {ocr_method}")
    console.print(Panel(ocr_text[:800] + ("..." if len(ocr_text) > 800 else ""),
                        title="Raw OCR Output", border_style="dim"))

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    console.print()
    console.rule("Stage 1: Extraction Only")
    r1 = stage_extraction_only(ocr_text, ocr_method, primary_model)
    console.print_json(json.dumps(r1.extracted, indent=2))

    if args.stage == 1:
        print_final_output(r1)
        _save(image_path, r1=r1)
        return

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    console.print()
    console.rule("Stage 2: Extraction + Single LLM Validation")
    r2 = stage_single_validation(ocr_text, ocr_method, r1.extracted, primary_model)
    console.print(f"  Confidence: {color_conf(r2.confidence)}")

    if args.stage == 2:
        print_final_output(r2)
        _save(image_path, r1=r1, r2=r2)
        return

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    console.print()
    console.rule("Stage 3: Extraction + Multi-LLM Validation")
    r3 = stage_multi_validation(ocr_text, ocr_method, r1.extracted, primary_model, available)
    console.print(f"  Confidence: {color_conf(r3.confidence)}  Escalated: {r3.escalated}")

    print_comparison(r1, r2, r3)
    print_final_output(r3)
    _save(image_path, r1=r1, r2=r2, r3=r3)


def _save(
    image_path: str,
    r1: Optional[PipelineResult] = None,
    r2: Optional[PipelineResult] = None,
    r3: Optional[PipelineResult] = None,
) -> None:
    out: dict = {}
    if r1: out["stage_1"] = r1.to_dict()
    if r2: out["stage_2"] = r2.to_dict()
    if r3: out["stage_3"] = r3.to_dict()
    out_path = Path(image_path).stem + "_pipeline_output.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    console.print(f"[bold green]Saved → {out_path}")


if __name__ == "__main__":
    main()