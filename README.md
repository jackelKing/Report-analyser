# Medical OCR Pipeline (Local LLM + OCR)

End-to-end pipeline:
Image → OCR → LLM → Validation → Correction → Structured JSON

## Features
- OpenCV + Tesseract OCR
- Local LLM processing using Ollama
- Multi-stage validation
- Confidence scoring
- Fully offline (no API keys)

## Requirements
- Python 3.9+
- Tesseract OCR (install separately)
- Ollama

## Install
pip install -r requirements.txt

## Run
1. Start Ollama:
   ollama serve

2. Run app:
   streamlit run app.py

## Models (Ollama)
ollama pull mistral
ollama pull llama3
ollama pull mixtral

## Output Files
- verified_prescription.json
- correction_analysis.json
- full_pipeline_report.json

## Privacy
- 100% local processing
- No API keys
- No external calls

## Structure
.
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
