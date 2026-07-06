# Damage Claim Verification System

A multi-modal AI pipeline that automates the review of insurance damage claims by analyzing submitted images using GPT-4o. Built for the HackerRank Orchestrate June 2026 hackathon.

**Result: Ranked #273 out of 1,773 participants (Top 15%)**

![HackerRank Orchestrate Certificate](doc/certificate.png)

[View Leaderboard](https://www.hackerrank.com/contests/hackerrank-orchestrate-june26/challenges/multi-modal-review/leaderboard)

---

## What This Project Does

Insurance companies receive thousands of damage claims every day — for cars, laptops, and packages. Reviewing each claim manually takes time and is inconsistent.

This system automates that review process. For each claim, it:

1. Reads the user's description of the damage
2. Looks at the images submitted with the claim
3. Checks the user's past claim history for fraud risk signals
4. Verifies whether the images meet minimum evidence standards
5. Produces a structured verdict: **supported**, **contradicted**, or **not enough information**

The final output is a CSV file with a detailed decision for every claim, ready for downstream processing or human escalation.

---

## The Problem

Each claim comes with:
- A conversation transcript (what the user described)
- One or more photos (what the user submitted)
- The user's historical claim record
- A checklist of minimum evidence requirements per object type

The system must answer these questions for each claim:

| Question | Output Field |
|---|---|
| Are the images valid and usable? | `valid_image` |
| Do the images meet evidence standards? | `evidence_standard_met` |
| What damage is visible? | `issue_type`, `object_part`, `severity` |
| Does the image support the claim? | `claim_status` |
| Are there fraud or risk signals? | `risk_flags` |

---

## How It Works

### Architecture Overview

The system is a single-pass pipeline — one VLM call per claim, no chained models.

```
Input Claim (CSV row)
       |
       +---> History Checker    (user_history.csv)
       |         Looks up past claim count, flags frequent filers
       |
       +---> Evidence Checker   (evidence_requirements.csv)
       |         Loads the minimum image rules for this object type (car/laptop/package)
       |
       +---> Prompt Builder
       |         Assembles the system prompt + user context into a single structured prompt
       |         Injects: claim transcript, history summary, evidence checklist, image IDs
       |
       +---> VLM Client (GPT-4o)
       |         Sends base64-encoded images + prompt to the vision model
       |         Returns a structured JSON verdict
       |
       +---> Post-Processor
                 Validates all fields against allowed value lists
                 Merges VLM risk flags with history-based risk flags
                 Writes the final row to output.csv
```

### Key Design Decisions

**Single-pass collapsed pipeline**
Instead of calling a text model and then a vision model separately, everything — the claim, history, evidence rules, and images — is sent in one call to GPT-4o. This halves latency and cost.

**Strict prompt engineering**
The system prompt contains 17 explicit rules covering edge cases like:
- Reflections on trackpads mistaken for scratches
- Package seal creases mistaken for tears
- Screenshots submitted instead of real photos
- Images showing the wrong part or object
- Empty box photos that cannot prove a missing item

**11 ground-truth few-shot examples**
The prompt includes labeled examples for every decision category: supported, contradicted, and not-enough-information — covering cars, laptops, and packages.

**HEIC/AVIF image conversion**
Several test images were disguised as `.jpg` files but were actually in HEIC or AVIF format. The VLM API rejects these. The pipeline detects them by reading the file header and converts them to standard JPEG in memory before sending.

**Adaptive rate limiting**
When the API returns a 429 (rate limit) error, the client reads the exact retry duration from the response header and waits precisely that long, plus a 2-second buffer.

**Post-processing validation**
Every field in the VLM output is validated against a strict allowed-values list before writing to CSV. Any invalid value is replaced with a safe default rather than crashing.

---

## Evaluation Results

Evaluated on 20 labeled sample claims (`dataset/sample_claims.csv`), comparing two strategies:

| Metric | Strategy 1: Direct JSON | Strategy 2: Chain-of-Thought |
|---|:---:|:---:|
| Claim Status Accuracy | 75.0% | 75.0% |
| Claim Status Macro-F1 | 0.543 | 0.593 |
| Issue Type Accuracy | 65.0% | 60.0% |
| Object Part Accuracy | 90.0% | 80.0% |
| Evidence Standard Accuracy | 85.0% | 85.0% |
| Severity Accuracy | 35.0% | 35.0% |
| Avg Latency per Call | 2.71s | 3.01s |
| Estimated Cost (20 claims) | $0.132 | $0.136 |

**Strategy 1 (Direct JSON) was selected** for the final run due to better issue type accuracy, better object part accuracy, and lower cost — despite CoT having a marginally better claim status F1.

---

## Project Structure

```
.
├── code/
│   ├── main.py                  # Entry point — runs the full pipeline
│   ├── prompt.py                # Builds system and user prompts
│   ├── vlm_client.py            # Handles GPT-4o API calls, image encoding, retries
│   ├── evidence_checker.py      # Loads and filters evidence requirements by object type
│   ├── history_checker.py       # Looks up user claim history and generates risk flags
│   ├── evaluate.py              # Shortcut wrapper for the evaluation script
│   ├── README.md                # Setup and usage details
│   └── evaluation/
│       ├── main.py              # Evaluation script — compares predictions vs ground truth
│       └── evaluation_report.md # Full metrics report with strategy comparison
├── dataset/
│   ├── claims.csv               # Test claims (no labels) — pipeline runs on this
│   ├── sample_claims.csv        # Sample claims with expected outputs — used for eval
│   ├── user_history.csv         # Per-user claim history and risk context
│   ├── evidence_requirements.csv# Minimum image requirements per object type
│   └── images/
│       ├── sample/              # Images for sample claims
│       └── test/                # Images for test claims
├── output.csv                   # Final predictions (44 claims)
└── AGENTS.md                    # Rules for AI coding tools used during development
```

---

## Setup and Usage

### Requirements

```bash
pip install openai pillow pillow-heif pandas
```

### Environment

Create a `.env` file in the root of the repository:

```env
OPENAI_API_KEY=your_openai_key_here
```

Optional overrides:
- `VLM_PROVIDER` — `openai` (default) or `gemini`
- `OPENAI_MODEL` — default is `gpt-4o`

### Run predictions on the test set

```bash
python code/main.py --input dataset/claims.csv --output output.csv
```

### Run evaluation on the labeled sample set

```bash
python code/evaluation/main.py
```

### Verify output CSV format

```bash
python code/main.py --verify output.csv
```

---

## Output Schema

Each row in `output.csv` contains:

| Column | Description |
|---|---|
| `user_id` | Claim submitter |
| `image_paths` | Paths to submitted images |
| `user_claim` | Original claim transcript |
| `claim_object` | `car`, `laptop`, or `package` |
| `evidence_standard_met` | `true` / `false` — are the images sufficient to review this claim? |
| `evidence_standard_met_reason` | One-sentence explanation |
| `risk_flags` | Semicolon-separated flags, e.g. `blurry_image;wrong_angle`, or `none` |
| `issue_type` | What damage is visible: `dent`, `scratch`, `crack`, `water_damage`, etc. |
| `object_part` | Which part: `rear_bumper`, `screen`, `seal`, etc. |
| `claim_status` | `supported`, `contradicted`, or `not_enough_information` |
| `claim_status_justification` | Concise explanation referencing image IDs |
| `supporting_image_ids` | Which images were used to reach the decision |
| `valid_image` | `true` / `false` — is the image usable for automated review? |
| `severity` | `none`, `low`, `medium`, `high`, or `unknown` |

---

## Author

Satya Prakash
[LinkedIn](https://www.linkedin.com/in/satyaiscoding/) · [GitHub](https://github.com/SatyaisCoding)
