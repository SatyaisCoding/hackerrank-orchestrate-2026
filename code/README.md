# Multi-Modal Evidence Review System

This system automates the verification of damage claims using submitted images, claim conversation transcripts, user claim histories, and evidence checklist requirements.

## Setup
```bash
pip install openai pillow pillow-heif pandas
```

## Environment
Create a `.env` file in the root of the repository with:
```env
OPENAI_API_KEY=your_key_here
```

*(Optional environment variables)*:
* `VLM_PROVIDER="openai"` (options: `openai`, `gemini`)
* `OPENAI_MODEL="gpt-4o"` (default)

---

## Usage Instructions

### 1. Run Evaluation
To execute the evaluation pipeline on the sample claims dataset (`dataset/sample_claims.csv`) and output the field-level metrics comparison:
```bash
python code/evaluation/main.py
```
Or use the wrapper script:
```bash
python code/evaluate.py
```

### 2. Run Final Predictions
To process claims and write the predictions to `output.csv`:
```bash
python code/main.py --input dataset/claims.csv --output output.csv
```

---

## Approach & Architecture Overview

Our system is engineered around a modular, highly robust single-pass Vision-Language Model (VLM) pipeline. Below is an overview of the key design and implementation strategies:

### 1. Single-Pass Collapsed Pipeline
* Rather than calling a text-only LLM followed by a visual VLM (which doubles API latency and cost), we feed the raw chat transcript, user history summaries, and minimum evidence checklists directly alongside base64-encoded images to a single visual VLM call (`gpt-4o`).
* The model returns a structured JSON block conforming to the exact schema, which is parsed and validated in Python.

### 2. Dynamic Evidence Requirements lookup
* Prior to the VLM pass, the system reads `dataset/evidence_requirements.csv` and queries all rules that match the claim's object class (`car`, `laptop`, or `package`) or apply to `all`.
* These rules are formatted as a checklist and injected into the prompt context, giving the VLM direct visual evaluation standards.

### 3. Visual Accuracy Calibration (Resolving Hallucinations)
To optimize classification precision, we implemented strict prompt instructions:
* **Invisible Parts**: If a claimed part is not visible, the VLM outputs the claimed part as the `object_part` but marks `claim_status = not_enough_information`.
* **Visual Mismatches**: If a wrong part or wrong object is shown, it is classified as `claim_status = contradicted` (rather than `not_enough_information`), with the visible part and damage reported.
* **Surface Skepticism**: Added guidelines to prevent reflections/glares on shiny surfaces (like trackpads) or creases on package seals from being incorrectly flagged as scratches or tears.
* **11 Ground-Truth Few-Shots**: Embedded structured JSON examples covering positive, negative, and edge-case visual conditions.

### 4. HEIC/AVIF in-Memory Conversion
* Several submitted test images are formatted as HEIC/AVIF but saved with a `.jpg` extension. Standard VLM APIs reject raw HEIC/AVIF binaries with `HTTP 400`.
* **Resolution**: Our pipeline uses `pillow` and `pillow-heif` to inspect the magic header (`ftyp`). If an AVIF/HEIC signature is detected, the image is converted to standard compliant JPEG in-memory prior to base64 encoding.

### 5. Adaptive 429 Rate Limit Throttling
* Free-tier and team accounts have restricted tokens per minute (TPM) limits.
* **Resolution**: Our HTTP client parses rate limit errors (`HTTP 429`) dynamically. It extracts the exact duration required to retry (e.g. `124ms` or `1.5s`) using a unit-aware regex parser, sleeps for that duration with a `2.0s` safety buffer, and resumes execution seamlessly.
