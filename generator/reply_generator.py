"""RAG + few-shot reply generation for eval set emails."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.llm_client import generate
from generator.retriever import Retriever, email_text

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def format_examples(examples: list[dict]) -> str:
    parts = []
    for i, ex in enumerate(examples, 1):
        ce = ex["customer_email"]
        parts.append(
            f"--- Example {i} (similarity: {ex.get('similarity', 'N/A')}) ---\n"
            f"Customer email:\nSubject: {ce['subject']}\n{ce['body']}\n\n"
            f"Agent reply:\n{ex['sent_reply']}\n"
        )
    return "\n".join(parts)


def build_prompt(item: dict, examples: list[dict]) -> str:
    ce = item["customer_email"]
    ctx = item.get("context", {})
    return f"""You are a professional customer support agent. Write a suggested reply to the new customer email below.

Rules:
- Be empathetic, professional, and concise
- Address every issue the customer raised
- Use only information from the customer email and retrieved examples — do not invent policies, refunds, or timelines
- End with a clear next step
- Include a greeting and professional sign-off

Here are similar past cases from our support history (use as style and resolution guidance):

{format_examples(examples)}

--- NEW INCOMING EMAIL ---
Category: {item.get('category', 'general')}
Sentiment: {ctx.get('sentiment', 'neutral')}
Customer tier: {ctx.get('tier', 'standard')}

Subject: {ce['subject']}
{ce['body']}

Write only the suggested reply email body (no subject line, no JSON)."""


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = DATA_DIR / "eval_set.json"
    with open(eval_path, encoding="utf-8") as f:
        eval_set = json.load(f)

    retriever = Retriever(k=3)
    results = []

    for i, item in enumerate(eval_set):
        print(f"[{i + 1}/{len(eval_set)}] Generating reply for {item['id']}...")
        examples = retriever.retrieve(item)
        prompt = build_prompt(item, examples)
        generated = generate(prompt, temperature=0.7)

        results.append({
            "id": item["id"],
            "category": item["category"],
            "customer_email": item["customer_email"],
            "context": item.get("context", {}),
            "sent_reply": item["sent_reply"],
            "retrieved_examples": [e["id"] for e in examples],
            "retrieved_similarity": [e["similarity"] for e in examples],
            "generated_reply": generated,
        })

    out_path = RESULTS_DIR / "generated_replies.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(results)} generated replies to {out_path}")


if __name__ == "__main__":
    main()
