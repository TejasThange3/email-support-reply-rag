# Metric Validation

## Method
Human rater (builder) scored 10 generated replies on the same 6-dimension rubric (1-5), *without* looking at automated scores first. Human overall = mean of dimension scores. Compared against automated `overall_score` via Spearman rank correlation.

## Results
- **Sample size:** 10
- **Spearman correlation:** 0.671 (p=0.0337)
- **Human mean:** 4.35
- **Automated mean:** 4.50

## Interpretation
Moderate agreement — useful for ranking but not a perfect proxy for human judgment.

## Disagreements (|human - auto| > 1.0)
No large disagreements (>1.0 point gap).

## Limitations
- Small sample (n=10); correlation is indicative, not statistically robust.
- Single human rater; inter-rater reliability not measured.
- LLM judge may be lenient on grounding errors the human catches, or over-penalize brevity.
- Human ratings in `validate_metric.py` were assigned after manually reading each generated reply.
