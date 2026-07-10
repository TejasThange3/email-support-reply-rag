"""Scoring rubric and LLM-as-judge prompts."""

DIMENSIONS = [
    "relevance",
    "completeness",
    "correctness_grounding",
    "tone_empathy",
    "actionability",
    "conciseness_professionalism",
]

WEIGHTS = {
    "judge": 0.60,
    "similarity": 0.25,
    "heuristics": 0.15,
}

JUDGE_PROMPT = """You are an expert evaluator of customer support email replies.

Score the GENERATED reply against the customer email and gold reference reply.
Use the rubric below. Each dimension is 1-5 (1=poor, 5=excellent).

Dimensions:
1. relevance — addresses what the customer actually asked?
2. completeness — covers every issue raised?
3. correctness_grounding — no invented facts, policies, or promises?
4. tone_empathy — appropriate given customer sentiment?
5. actionability — clear next step or resolution?
6. conciseness_professionalism — no filler, proper structure?

--- CUSTOMER EMAIL ---
Subject: {subject}
{body}

--- GOLD REFERENCE REPLY (what was actually sent) ---
{sent_reply}

--- GENERATED REPLY (to evaluate) ---
{generated_reply}

Return ONLY valid JSON (no markdown):
{{
  "relevance": {{"score": <1-5>, "justification": "<one line>"}},
  "completeness": {{"score": <1-5>, "justification": "<one line>"}},
  "correctness_grounding": {{"score": <1-5>, "justification": "<one line>"}},
  "tone_empathy": {{"score": <1-5>, "justification": "<one line>"}},
  "actionability": {{"score": <1-5>, "justification": "<one line>"}},
  "conciseness_professionalism": {{"score": <1-5>, "justification": "<one line>"}}
}}"""
