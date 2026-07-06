# Damage Claim Verification AI

A multi-modal AI pipeline that automates insurance damage-claim verification by analyzing images and structured data using GPT-4o.

## Overview
Built in ~10 hours for HackerRank's Orchestrate June 2026 challenge, this project uses structured prompting with a multi-modal LLM to assess damage claims — reducing manual review time and flagging inconsistencies automatically.

## Result
🏆 **Ranked #273 / 1,773 (Top 15%)** — [View leaderboard](https://www.hackerrank.com/contests/hackerrank-orchestrate-june26/challenges/multi-modal-review/leaderboard)

![HackerRank Orchestrate Certificate](doc/certificate.png)

## Tech Stack
- Python
- GPT-4o (multi-modal)
- Structured prompting

## How it works
1. Accepts a damage claim submission (image + claim details)
2. Analyzes the image using GPT-4o's vision capabilities
3. Cross-references visual damage assessment against claim description
4. Flags inconsistencies or approves the claim based on structured output

## Setup
```bash
git clone https://github.com/SatyaisCoding/hackerrank-orchestrate-2026.git
cd hackerrank-orchestrate-2026
pip install -r code/requirements.txt
```

Set your OpenAI API key:
```bash
# Create a .env file (never commit this)
echo "OPENAI_API_KEY=your-key-here" > .env
```

Run predictions:
```bash
python code/main.py --input dataset/claims.csv --output output.csv
```

Run evaluation:
```bash
python code/evaluation/main.py
```

## Repository Layout

```text
.
├── AGENTS.md                         # Rules for AI coding tools + transcript logging
├── problem_statement.md              # Full task description and I/O schema
├── README.md                         # You are here
├── code/                             # Full solution
│   ├── main.py                       # Main entry point
│   ├── prompt.py                     # Prompt engineering with few-shot examples
│   ├── vlm_client.py                 # VLM client with HEIC/AVIF auto-conversion
│   ├── evidence_checker.py           # Evidence standard checker
│   ├── history_checker.py            # User history risk checker
│   ├── evaluate.py                   # Evaluation wrapper
│   ├── README.md                     # Detailed code documentation
│   └── evaluation/
│       ├── main.py                   # Evaluation entry point
│       └── evaluation_report.md      # Strategy comparison and metrics
└── dataset/
    ├── sample_claims.csv             # Inputs + expected outputs for development
    ├── claims.csv                    # Inputs only; predictions target
    ├── user_history.csv              # Historical claim counts and risk context
    ├── evidence_requirements.csv     # Minimum image evidence requirements
    └── images/
        ├── sample/                   # Images referenced by sample_claims.csv
        └── test/                     # Images referenced by claims.csv
```

## Author
Satya Prakash — [LinkedIn](https://www.linkedin.com/in/satyaiscoding/) · [GitHub](https://github.com/SatyaisCoding)
