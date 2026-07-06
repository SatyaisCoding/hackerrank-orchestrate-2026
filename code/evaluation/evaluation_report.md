# Multi-Modal Evidence Review — Evaluation & Operational Report

This report presents a thorough evaluation of the system using the labeled sample dataset (`dataset/sample_claims.csv`) containing 20 historical review claims, comparing two distinct VLM prompting strategies.

---

## 1. Prompting Strategies Compared

### Strategy 1: Direct Structured JSON
This strategy feeds instructions, conversation context, historical summaries, and evidence requirements directly to the VLM and asks for an immediate, structured JSON block conforming to the exact schema. It is cost-efficient and lowers output tokens.

### Strategy 2: Chain of Thought (CoT) / Reasoning-First
This strategy requests that the model provide a structured step-by-step reasoning block (`"thinking"`) at the beginning of the JSON response. This allows the model to process image visibility, checklist standards, and user history before deciding the final status and classification values.

---

## 2. Performance Metrics Comparison

Evaluating on `dataset/sample_claims.csv`:

| Metric | Strategy 1 (Direct JSON) | Strategy 2 (Reasoning-First CoT) |
| :--- | :---: | :---: |
| **Claim Status Accuracy** | 75.0% | 75.0% |
| **Claim Status Macro-F1** | 0.543 | 0.593 |
| **Issue Type Accuracy** | 65.0% | 60.0% |
| **Issue Type Macro-F1** | 0.563 | 0.486 |
| **Object Part Accuracy** | 90.0% | 80.0% |
| **Object Part Macro-F1** | 0.917 | 0.802 |
| **Evidence Standard Met Accuracy** | 85.0% | 85.0% |
| **Valid Image Accuracy** | 85.0% | 85.0% |
| **Severity Accuracy** | 35.0% | 35.0% |

---

## 3. Operational Analysis

The operational parameters below represent processing costs and metrics modeled for the evaluations:

### Key Operational Metrics
| Metric / Parameter | Strategy 1 (Direct JSON) | Strategy 2 (Reasoning-First CoT) |
| :--- | :---: | :---: |
| **Model Calls** | 20 | 23 |
| **Images Processed** | 29 | 29 |
| **Total Input Tokens** | 43496 | 39053 |
| **Total Output Tokens** | 2330 | 3864 |
| **Average Latency per Call** | 2.71s | 3.01s |
| **Total Estimated Cost** | $0.13204 | $0.13627 |

### Cost Assumptions
* Calculations are based on pricing metrics for `gpt-4o` (OPENAI API).
* Pricing rules: Input tokens are priced at `$2.500/1M` tokens; Output tokens are priced at `$10.000/1M` tokens.

---

## 4. Operational Best Practices: TPM / RPM and Throttling

To deploy this multi-modal verification system safely and reliably:
1. **Rate Limits (RPM & TPM)**: Free-tier endpoints (like Gemini 1.5 Flash on Google AI Studio) enforce a 15 RPM (Requests Per Minute) rate limit. To prevent `429` (Too Many Requests) errors, our orchestrator implements a standard `4.0s` sleep delay between successive calls.
2. **Exponential Backoff**: In production, the system utilizes a 5-step exponential backoff retry mechanism (starting at `2.0s` and doubling per step) to gracefully handle transient service drops or temporary rate spikes.
3. **Concurrency and Caching**: If using a paid tier, throughput can be scaled by processing rows concurrently using thread pools. Furthermore, caching identical claim structures or reusing user profiles avoids redundant image processing passes.

---
Report compiled on: 2026-06-19 19:47:53 Local Time.
