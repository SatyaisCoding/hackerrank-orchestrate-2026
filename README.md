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
git clone https://github.com/SatyaisCoding/damage-claim-verification-ai
cd damage-claim-verification-ai
pip install -r requirements.txt
```

## Author
Satya Prakash — [LinkedIn](https://www.linkedin.com/in/satyaiscoding/) · [GitHub](https://github.com/SatyaisCoding)
