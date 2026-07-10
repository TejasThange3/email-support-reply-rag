"""Generate synthetic support email dataset and split into corpus + eval sets."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.llm_client import generate

DATA_DIR = ROOT / "data"

CATEGORIES = [
    "refund_request",
    "billing_dispute",
    "technical_bug",
    "cancellation",
    "angry_escalation",
    "simple_faq",
    "positive_feedback",
    "feature_request",
    "mixed_multi_issue",
    "shipping_delay",
]

BATCH_PROMPT = """You are generating realistic customer support email data for a SaaS company.

Generate exactly {count} email-reply pairs as a JSON array. Each object must have:
- "id": unique string like "email_001"
- "category": one of {categories}
- "customer_email": object with "subject" (string) and "body" (string, 50-150 words). Include order/ticket numbers sometimes.
- "context": object with "sentiment" (frustrated/neutral/positive/urgent) and "tier" (free/premium/enterprise)
- "sent_reply": the professional support reply that was actually sent. Empathetic opener, addresses every point, clear next step, professional sign-off.

Make each pair distinct and realistic. Cover varied categories across the batch.
Return ONLY valid JSON array, no markdown fences."""


def parse_json_array(text: str) -> list:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def generate_batch(start_id: int, count: int) -> list:
    prompt = BATCH_PROMPT.format(count=count, categories=CATEGORIES)
    raw = generate(prompt, temperature=0.9)
    items = parse_json_array(raw)
    for i, item in enumerate(items):
        item["id"] = f"email_{start_id + i:03d}"
    return items


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_items: list = []
    batch_size = 5
    total = 35

    for start in range(1, total + 1, batch_size):
        count = min(batch_size, total - len(all_items))
        print(f"Generating batch starting at {start} ({count} items)...")
        batch = generate_batch(start, count)
        all_items.extend(batch)
        print(f"  Got {len(batch)} items (total: {len(all_items)})")

    # Split: ~75% corpus, ~25% eval (held out)
    eval_count = 10
    corpus = all_items[:-eval_count]
    eval_set = all_items[-eval_count:]

    corpus_path = DATA_DIR / "corpus.json"
    eval_path = DATA_DIR / "eval_set.json"

    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(corpus)} rows to {corpus_path}")
    print(f"Wrote {len(eval_set)} rows to {eval_path}")


if __name__ == "__main__":
    main()
