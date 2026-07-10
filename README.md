# Hiver Open Challenge — Suggested Reply Generator & Evaluation System

Given an incoming support email, this project generates a **suggested reply grounded in past email–reply pairs**, then **scores how good each reply is** using a hybrid evaluation system with human calibration.

Built with **Python**, **Google Gemini API** (`gemini-3.1-flash-lite` for generation, `gemini-embedding-001` for retrieval and similarity), and a single shared LLM client (`common/llm_client.py`) so the provider can be swapped in ~5 lines.

> **AI assistant disclosure:** This repository was built with assistance from **Cursor AI** (Claude).

---

## Dataset

**Source:** Synthetic but structured data generated via Gemini, covering 10 support scenario categories:

`refund_request`, `billing_dispute`, `technical_bug`, `cancellation`, `angry_escalation`, `simple_faq`, `positive_feedback`, `feature_request`, `mixed_multi_issue`, `shipping_delay`

**Size:** 35 email→reply pairs total.

**Split (critical for honest evaluation):**

| File | Rows | Purpose |
|---|---|---|
| `data/corpus.json` | 25 | Historical pool — the generator retrieves from this at inference time |
| `data/eval_set.json` | 10 | Held-out "new" emails — `sent_reply` is gold reference for evaluator only, never shown to generator |

Testing on held-out emails ensures the system isn't just echoing answers it already saw. The category spread mirrors a typical shared-inbox support queue (billing, bugs, cancellations, FAQs, escalations, etc.).

---

## Generator — RAG + Few-Shot

For each eval email, the system:
1. Embeds the incoming email and retrieves the **top-3** most similar past cases from `corpus.json` (cosine similarity on `gemini-embedding-001` vectors).
2. Inserts those cases as few-shot examples in the prompt.
3. Calls Gemini to generate a suggested reply.

### Why RAG over alternatives?

| Approach | Trade-off |
|---|---|
| **Prompting only** | Fastest, but generic — never learns from your specific past resolutions. Fails the brief. |
| **Fine-tuning** | Best long-run style match, but needs GPU/training pipeline and far more than 35 examples. Not feasible in a timed challenge; risks memorization on small data. |
| **RAG + few-shot (chosen)** | Grounds every reply in real precedent, no training step, scales as corpus grows. Standard production pattern for "suggested reply" in support tools. Small latency cost for embedding + retrieval (free-tier embeddings). |

Output: `results/generated_replies.json` — includes retrieved example IDs, similarities, gold reply, and generated reply.

---

## Accuracy System

### What "accurate" means

Exact string match is meaningless for open-ended text. Here, **accurate** means the reply:
- Correctly addresses everything the customer raised
- Uses only true/grounded information (no invented policies or promises)
- Matches tone and structure a real agent would send as-is or with minimal editing

### Rubric (1–5 per dimension)

1. **Relevance** — addresses what the customer asked?
2. **Completeness** — covers every issue raised?
3. **Correctness / Grounding** — no invented facts?
4. **Tone & Empathy** — appropriate for sentiment?
5. **Actionability** — clear next step?
6. **Conciseness / Professionalism** — proper structure, no filler?

### Hybrid scoring (weighted)

| Signal | Weight | Method |
|---|---|---|
| LLM-as-judge | 60% | Separate Gemini prompt scores each dimension with justification |
| Embedding similarity | 25% | Cosine similarity between generated and gold reply embeddings |
| Heuristics | 15% | Greeting/sign-off, length ratio, entity coverage (no API call) |

**Formula:** `overall = 0.60 × judge_avg + 0.25 × similarity + 0.15 × heuristics`

Weights are a judgment call — stated explicitly so reviewers can challenge them.

### Metric validation

To show the score isn't "just a number":
- Builder manually rated all 10 generated replies on the same rubric **without** looking at automated scores first.
- Compared human overall vs automated overall via **Spearman correlation**.

**Result:** Spearman r = **0.671** (moderate agreement, n=10).

Notable disagreements:
- **email_032**: Automated score 4.70 vs human 4.17 — judge missed that "cancelled immediately" omits end-of-cycle access date.
- **email_034**: Judge caught the $250 vs $151 refund error (grounding score 2) — shows the rubric works for factual errors.
- **email_026/031**: Both lack the gold reply's immediate workaround (manual data export) — completeness gap the judge partially caught.

See `results/metric_validation.md` for full analysis and limitations.

---

## Results (sample)

| id | category | judge_avg | overall_score |
|---|---|---|---|
| email_027 | billing_dispute | 3.83 | 4.06 |
| email_031 | technical_bug | 4.17 | 4.25 |
| email_034 | billing_dispute | 4.50 | 4.44 |
| email_033 | feature_request | 5.00 | 4.74 |
| email_028 | positive_feedback | 4.83 | 4.67 |

**Mean overall score:** 4.50 across 10 eval emails. Full breakdown in `results/report.md` and `results/scores.csv`.

---

## Tools & Technologies

| Layer | Tool |
|---|---|
| Language | Python 3.12 |
| LLM (generation) | Google Gemini — `gemini-3.1-flash-lite` |
| Embeddings | Gemini — `gemini-embedding-001` |
| SDK | `google-genai` |
| Data | `pandas`, `numpy`, `scipy` |
| Retry | `tenacity` |
| Env | `python-dotenv` |
| Dashboard | `streamlit`, `plotly` — interactive reviewer UI (`app.py`) |

---

## How to Run

```bash
# 1. Setup
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
cp .env.example .env            # paste your GEMINI_API_KEY

# 2. Pipeline (run in order)
python dataset/generate_dataset.py
python generator/reply_generator.py
python evaluator/evaluate.py
python evaluator/validate_metric.py
```

**Note:** `corpus_embeddings.json` is cached after first run to avoid re-embedding. Delete it to force refresh.

**Rate limits:** Free tier ≈15 RPM. The client sleeps 4s between calls and retries on 429.

### Interactive Dashboard (stretch goal — implemented)

Per the plan's stretch goal, a **Streamlit dashboard** is included so reviewers can explore results without reading raw JSON/CSV:

```bash
streamlit run app.py
```

Opens a browser dashboard with:
- **Dashboard** — score overview, category breakdown, histogram
- **Explore Replies** — side-by-side generated vs gold reply, radar charts, RAG precedents
- **Metric Validation** — human vs automated scatter plot, Spearman r, interactive self-rating
- **Live Demo** — paste any email and generate a RAG-grounded reply in real time

> **For reviewers:** Start here if you only want to browse — no need to re-run the full pipeline.

---

## Stretch Goals Status

| Goal | Status |
|---|---|
| Streamlit dashboard over `scores.csv` | ✅ Implemented — `app.py` |
| Vary retrieval `k` (1 vs 3 vs 5) and report effect | ❌ Not implemented (timeboxed out) |
| A/B two generator prompt variants | ❌ Not implemented (timeboxed out) |

---

## Project Structure

```
├── app.py                 # Streamlit interactive dashboard
├── data/                  # corpus.json + eval_set.json
├── dataset/               # generate_dataset.py
├── generator/             # retriever.py + reply_generator.py
├── evaluator/             # rubric.py, evaluate.py, validate_metric.py
├── common/                # llm_client.py (shared Gemini wrapper)
├── results/               # generated_replies.json, scores.csv, reports
├── requirements.txt
└── README.md
```
