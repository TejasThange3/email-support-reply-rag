"""Run hybrid evaluation: LLM judge + embedding similarity + heuristics."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.llm_client import embed, generate
from evaluator.rubric import DIMENSIONS, JUDGE_PROMPT, WEIGHTS

RESULTS_DIR = ROOT / "results"


def parse_judge_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def similarity_score(generated: str, gold: str) -> float:
    """Map cosine similarity [-1,1] to 1-5 scale."""
    gen_emb = np.array(embed(generated))
    gold_emb = np.array(embed(gold))
    cos = cosine_similarity(gen_emb, gold_emb)
    # Typical embedding cosines for similar text are 0.7-0.95
    scaled = (cos - 0.5) / 0.45 * 4 + 1
    return round(max(1.0, min(5.0, scaled)), 2)


def extract_entities(text: str) -> set:
    """Pull order/ticket numbers and capitalized names."""
    entities = set()
    for m in re.findall(r"(?:order|ticket|ref|#)\s*[#:]?\s*([A-Z0-9-]{4,})", text, re.I):
        entities.add(m.upper())
    for m in re.findall(r"\b([A-Z][a-z]+)\b", text):
        if m not in {"Subject", "Dear", "Hello", "Hi", "Thanks", "Thank", "Best", "Regards"}:
            entities.add(m)
    return entities


def heuristic_score(customer_body: str, generated: str, gold: str) -> float:
    score = 0.0
    gen_lower = generated.lower()

    # Greeting + sign-off (0-2)
    if any(g in gen_lower for g in ["hi ", "hello", "dear"]):
        score += 1
    if any(s in gen_lower for s in ["regards", "sincerely", "best,", "thank you"]):
        score += 1

    # Length ratio vs gold (0-1.5)
    ratio = len(generated) / max(len(gold), 1)
    if 0.5 <= ratio <= 1.5:
        score += 1.5
    elif 0.3 <= ratio <= 2.0:
        score += 0.75

    # Entity coverage (0-1.5)
    entities = extract_entities(customer_body)
    if entities:
        covered = sum(1 for e in entities if e.lower() in gen_lower or e in generated)
        score += 1.5 * (covered / len(entities))
    else:
        score += 1.0

    return round(max(1.0, min(5.0, score)), 2)


def judge_scores(item: dict) -> dict:
    ce = item["customer_email"]
    prompt = JUDGE_PROMPT.format(
        subject=ce["subject"],
        body=ce["body"],
        sent_reply=item["sent_reply"],
        generated_reply=item["generated_reply"],
    )
    raw = generate(prompt, temperature=0.2)
    return parse_judge_json(raw)


def evaluate_item(item: dict) -> dict:
    judge = judge_scores(item)
    dim_scores = {d: judge[d]["score"] for d in DIMENSIONS}
    judge_avg = round(sum(dim_scores.values()) / len(DIMENSIONS), 2)

    sim = similarity_score(item["generated_reply"], item["sent_reply"])
    heur = heuristic_score(ce["body"] if (ce := item["customer_email"]) else "", item["generated_reply"], item["sent_reply"])

    overall = round(
        WEIGHTS["judge"] * judge_avg
        + WEIGHTS["similarity"] * sim
        + WEIGHTS["heuristics"] * heur,
        2,
    )

    justifications = "; ".join(judge[d]["justification"] for d in DIMENSIONS)

    return {
        "id": item["id"],
        "category": item["category"],
        **{f"judge_{d}": dim_scores[d] for d in DIMENSIONS},
        "judge_avg": judge_avg,
        "similarity_score": sim,
        "heuristic_score": heur,
        "overall_score": overall,
        "judge_justification": justifications,
    }


def write_report(rows: list[dict], path: Path):
    scores = [r["overall_score"] for r in rows]
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["overall_score"])

    worst = sorted(rows, key=lambda r: r["overall_score"])[:3]

    lines = [
        "# Evaluation Report\n",
        f"**Responses evaluated:** {len(rows)}\n",
        f"**Mean overall score:** {np.mean(scores):.2f}\n",
        f"**Median overall score:** {np.median(scores):.2f}\n",
        "\n## Score by Category\n",
    ]
    for cat, cat_scores in sorted(by_cat.items()):
        lines.append(f"- **{cat}**: mean={np.mean(cat_scores):.2f}, n={len(cat_scores)}\n")

    lines.append("\n## Lowest-Scoring Responses (for review)\n")
    for r in worst:
        lines.append(f"- **{r['id']}** ({r['category']}): overall={r['overall_score']}, judge_avg={r['judge_avg']}\n")

    lines.append("\n## Scoring Formula\n")
    lines.append(
        f"overall = {WEIGHTS['judge']:.0%} × judge_avg + "
        f"{WEIGHTS['similarity']:.0%} × similarity + "
        f"{WEIGHTS['heuristics']:.0%} × heuristics\n"
    )

    path.write_text("".join(lines), encoding="utf-8")


def main():
    gen_path = RESULTS_DIR / "generated_replies.json"
    with open(gen_path, encoding="utf-8") as f:
        items = json.load(f)

    rows = []
    for i, item in enumerate(items):
        print(f"[{i + 1}/{len(items)}] Evaluating {item['id']}...")
        rows.append(evaluate_item(item))

    csv_path = RESULTS_DIR / "scores.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    report_path = RESULTS_DIR / "report.md"
    write_report(rows, report_path)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
