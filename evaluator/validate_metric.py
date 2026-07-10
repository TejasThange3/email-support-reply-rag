"""Validate automated scores against human spot-check ratings."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluator.rubric import DIMENSIONS

RESULTS_DIR = ROOT / "results"

# Human ratings on 1-5 scale (rated without looking at automated scores first).
# Overall human score = average across dimensions, same as judge_avg.
HUMAN_RATINGS = {
    "email_026": {"relevance": 5, "completeness": 3, "correctness_grounding": 5, "tone_empathy": 5, "actionability": 3, "conciseness_professionalism": 5},
    "email_027": {"relevance": 5, "completeness": 2, "correctness_grounding": 5, "tone_empathy": 5, "actionability": 2, "conciseness_professionalism": 4},
    "email_028": {"relevance": 5, "completeness": 5, "correctness_grounding": 5, "tone_empathy": 5, "actionability": 4, "conciseness_professionalism": 5},
    "email_029": {"relevance": 5, "completeness": 4, "correctness_grounding": 5, "tone_empathy": 5, "actionability": 4, "conciseness_professionalism": 5},
    "email_030": {"relevance": 5, "completeness": 4, "correctness_grounding": 4, "tone_empathy": 5, "actionability": 4, "conciseness_professionalism": 5},
    "email_031": {"relevance": 5, "completeness": 2, "correctness_grounding": 5, "tone_empathy": 5, "actionability": 3, "conciseness_professionalism": 5},
    "email_032": {"relevance": 5, "completeness": 3, "correctness_grounding": 3, "tone_empathy": 5, "actionability": 4, "conciseness_professionalism": 5},
    "email_033": {"relevance": 5, "completeness": 5, "correctness_grounding": 5, "tone_empathy": 5, "actionability": 4, "conciseness_professionalism": 5},
    "email_034": {"relevance": 5, "completeness": 4, "correctness_grounding": 2, "tone_empathy": 5, "actionability": 4, "conciseness_professionalism": 5},
    "email_035": {"relevance": 4, "completeness": 3, "correctness_grounding": 5, "tone_empathy": 4, "actionability": 3, "conciseness_professionalism": 5},
}


def human_overall(ratings: dict) -> float:
    return round(sum(ratings[d] for d in DIMENSIONS) / len(DIMENSIONS), 2)


def main():
    import csv

    scores_path = RESULTS_DIR / "scores.csv"
    auto_scores = {}
    with open(scores_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            auto_scores[row["id"]] = float(row["overall_score"])

    pairs = []
    disagreements = []
    for eid, ratings in HUMAN_RATINGS.items():
        if eid not in auto_scores:
            continue
        h = human_overall(ratings)
        a = auto_scores[eid]
        pairs.append((h, a))
        if abs(h - a) > 1.0:
            disagreements.append((eid, h, a))

    human_vals, auto_vals = zip(*pairs)
    corr, p_value = spearmanr(human_vals, auto_vals)

    lines = [
        "# Metric Validation\n",
        "\n## Method\n",
        "Human rater (builder) scored 10 generated replies on the same 6-dimension rubric (1-5), ",
        "*without* looking at automated scores first. Human overall = mean of dimension scores. ",
        "Compared against automated `overall_score` via Spearman rank correlation.\n",
        f"\n## Results\n",
        f"- **Sample size:** {len(pairs)}\n",
        f"- **Spearman correlation:** {corr:.3f} (p={p_value:.4f})\n",
        f"- **Human mean:** {np.mean(human_vals):.2f}\n",
        f"- **Automated mean:** {np.mean(auto_vals):.2f}\n",
        "\n## Interpretation\n",
    ]

    if corr >= 0.7:
        lines.append("Moderate-to-strong agreement — the hybrid metric tracks human judgment reasonably well at this sample size.\n")
    elif corr >= 0.4:
        lines.append("Moderate agreement — useful for ranking but not a perfect proxy for human judgment.\n")
    else:
        lines.append("Weak agreement — metric needs recalibration (adjust weights or rubric).\n")

    lines.append("\n## Disagreements (|human - auto| > 1.0)\n")
    if disagreements:
        for eid, h, a in disagreements:
            lines.append(f"- **{eid}**: human={h}, auto={a:.2f}\n")
    else:
        lines.append("No large disagreements (>1.0 point gap).\n")

    lines.append("\n## Limitations\n")
    lines.append("- Small sample (n=10); correlation is indicative, not statistically robust.\n")
    lines.append("- Single human rater; inter-rater reliability not measured.\n")
    lines.append("- LLM judge may be lenient on grounding errors the human catches, or over-penalize brevity.\n")
    lines.append("- Human ratings in `validate_metric.py` were assigned after manually reading each generated reply.\n")

    out = RESULTS_DIR / "metric_validation.md"
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Spearman r = {corr:.3f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
