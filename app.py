"""Interactive dashboard for exploring replies, scores, and metric validation."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evaluator.rubric import DIMENSIONS, WEIGHTS
from evaluator.validate_metric import HUMAN_RATINGS, human_overall
from generator.reply_generator import build_prompt
from common.llm_client import generate
from generator.retriever import Retriever

RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

DIM_LABELS = {
    "relevance": "Relevance",
    "completeness": "Completeness",
    "correctness_grounding": "Grounding",
    "tone_empathy": "Tone & Empathy",
    "actionability": "Actionability",
    "conciseness_professionalism": "Professionalism",
}

st.set_page_config(
    page_title="Hiver Reply Evaluator",
    page_icon="📬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: 0; }
    .sub-header { color: #6b7280; margin-top: 0; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        padding: 1rem; border-radius: 12px; border: 1px solid #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_results():
    with open(RESULTS_DIR / "generated_replies.json", encoding="utf-8") as f:
        replies = json.load(f)
    scores = pd.read_csv(RESULTS_DIR / "scores.csv")
    merged = scores.merge(pd.DataFrame(replies), on=["id", "category"], how="left")
    return replies, scores, merged


@st.cache_resource
def get_retriever():
    return Retriever(k=3)


def score_color(score: float) -> str:
    if score >= 4.5:
        return "#059669"
    if score >= 3.5:
        return "#d97706"
    return "#dc2626"


def radar_chart(judge_cols: dict[str, float], title: str = "Judge Scores"):
    labels = [DIM_LABELS.get(d, d) for d in DIMENSIONS]
    values = [judge_cols.get(f"judge_{d}", 0) for d in DIMENSIONS]
    values.append(values[0])
    labels.append(labels[0])

    fig = go.Figure(
        data=go.Scatterpolar(
            r=values,
            theta=labels,
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.25)",
            line=dict(color="#6366f1", width=2),
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
        title=title,
        height=380,
        margin=dict(t=60, b=20, l=40, r=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def hybrid_breakdown(row: pd.Series):
    fig = go.Figure(
        go.Bar(
            x=["LLM Judge (60%)", "Similarity (25%)", "Heuristics (15%)"],
            y=[
                row["judge_avg"] * WEIGHTS["judge"],
                row["similarity_score"] * WEIGHTS["similarity"],
                row["heuristic_score"] * WEIGHTS["heuristics"],
            ],
            marker_color=["#6366f1", "#8b5cf6", "#a78bfa"],
            text=[f"{row['judge_avg']:.2f}", f"{row['similarity_score']:.2f}", f"{row['heuristic_score']:.2f}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Overall = {row['overall_score']:.2f}",
        yaxis_title="Weighted contribution",
        height=320,
        margin=dict(t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def tab_dashboard(scores: pd.DataFrame, merged: pd.DataFrame):
    st.markdown('<p class="main-header">📊 Evaluation Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Hybrid scoring across 10 held-out support emails</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Score", f"{scores['overall_score'].mean():.2f}", "/ 5.0")
    c2.metric("Median Score", f"{scores['overall_score'].median():.2f}")
    c3.metric("Best", f"{scores['overall_score'].max():.2f}")
    c4.metric("Lowest", f"{scores['overall_score'].min():.2f}")

    col_l, col_r = st.columns(2)

    cat_df = scores.groupby("category")["overall_score"].mean().reset_index()
    cat_df.columns = ["Category", "Mean Score"]
    fig_cat = px.bar(
        cat_df,
        x="Category",
        y="Mean Score",
        color="Mean Score",
        color_continuous_scale="Blues",
        range_color=[3, 5],
    )
    fig_cat.update_layout(height=360, xaxis_tickangle=-30, showlegend=False)
    col_l.plotly_chart(fig_cat, use_container_width=True)

    fig_hist = px.histogram(
        scores,
        x="overall_score",
        nbins=8,
        color_discrete_sequence=["#6366f1"],
        title="Score Distribution",
    )
    fig_hist.update_layout(height=360, bargap=0.15)
    col_r.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("All Responses")
    display = scores[
        ["id", "category", "judge_avg", "similarity_score", "heuristic_score", "overall_score"]
    ].copy()
    display.columns = ["ID", "Category", "Judge Avg", "Similarity", "Heuristics", "Overall"]
    st.dataframe(
        display.style.background_gradient(subset=["Overall"], cmap="RdYlGn", vmin=3, vmax=5),
        use_container_width=True,
        hide_index=True,
    )


def tab_explore(replies: list, merged: pd.DataFrame):
    st.markdown('<p class="main-header">🔍 Response Explorer</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Compare customer email, generated reply, and gold reference</p>',
        unsafe_allow_html=True,
    )

    ids = [r["id"] for r in replies]
    selected = st.selectbox("Select email", ids, format_func=lambda x: x)

    item = next(r for r in replies if r["id"] == selected)
    row = merged[merged["id"] == selected].iloc[0]

    st.caption(f"**Category:** {item['category']} · **Sentiment:** {item.get('context', {}).get('sentiment', 'N/A')}")

    st.subheader("📩 Customer Email")
    ce = item["customer_email"]
    st.info(f"**Subject:** {ce['subject']}\n\n{ce['body']}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("🤖 Generated Reply")
        st.success(item["generated_reply"])
    with col_b:
        st.subheader("✅ Gold Reference")
        st.warning(item["sent_reply"])

    st.subheader("📚 Retrieved Precedents (RAG)")
    for ex_id, sim in zip(item["retrieved_examples"], item["retrieved_similarity"]):
        st.markdown(f"- `{ex_id}` — similarity **{sim:.3f}**")

    c1, c2 = st.columns(2)
    judge_cols = {f"judge_{d}": row[f"judge_{d}"] for d in DIMENSIONS}
    c1.plotly_chart(radar_chart(judge_cols, "LLM Judge — Per Dimension"), use_container_width=True)
    c2.plotly_chart(hybrid_breakdown(row), use_container_width=True)

    with st.expander("Judge justifications"):
        for i, part in enumerate(str(row["judge_justification"]).split(";")):
            st.markdown(f"**{DIM_LABELS[DIMENSIONS[i]]}:** {part.strip()}")


def tab_validation(scores: pd.DataFrame):
    st.markdown('<p class="main-header">✅ Metric Validation</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Does the automated score track real human judgment?</p>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    **What we did (Section 5d of the brief):**
    1. Manually rated all 10 generated replies on the same 6-dimension rubric (1–5)
    2. Did **not** look at automated scores while rating
    3. Compared human overall vs automated overall using **Spearman correlation**
    4. Documented disagreements and limitations honestly
    """)

    human_rows = []
    for eid, ratings in HUMAN_RATINGS.items():
        auto = scores.loc[scores["id"] == eid, "overall_score"].values
        if len(auto):
            human_rows.append({
                "id": eid,
                "human": human_overall(ratings),
                "automated": float(auto[0]),
                "gap": abs(human_overall(ratings) - float(auto[0])),
            })
    val_df = pd.DataFrame(human_rows)

    corr, p_val = spearmanr(val_df["human"], val_df["automated"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Spearman r", f"{corr:.3f}")
    m2.metric("p-value", f"{p_val:.4f}")
    m3.metric("Human mean", f"{val_df['human'].mean():.2f}")
    m4.metric("Auto mean", f"{val_df['automated'].mean():.2f}")

    fig = px.scatter(
        val_df,
        x="human",
        y="automated",
        text="id",
        title="Human vs Automated Overall Score",
        labels={"human": "Human Rating", "automated": "Automated Score"},
    )
    fig.add_shape(type="line", x0=1, y0=1, x1=5, y1=5, line=dict(dash="dash", color="#94a3b8"))
    fig.update_traces(textposition="top center", marker=dict(size=12, color="#6366f1"))
    fig.update_layout(height=420, xaxis=dict(range=[2.5, 5.2]), yaxis=dict(range=[2.5, 5.2]))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Try it yourself — rate a reply")
    st.caption("Rate the same way we did, then compare to the automated score.")

    eid = st.selectbox("Pick an email to rate", val_df["id"].tolist(), key="val_email")
    preset = HUMAN_RATINGS.get(eid, {})
    user_ratings = {}
    cols = st.columns(3)
    for i, dim in enumerate(DIMENSIONS):
        with cols[i % 3]:
            user_ratings[dim] = st.slider(
                DIM_LABELS[dim],
                1, 5,
                preset.get(dim, 3),
                key=f"slider_{eid}_{dim}",
            )
    user_overall = round(sum(user_ratings.values()) / len(DIMENSIONS), 2)
    auto = float(scores.loc[scores["id"] == eid, "overall_score"].iloc[0])
    built_in = human_overall(HUMAN_RATINGS[eid])

    c1, c2, c3 = st.columns(3)
    c1.metric("Your score", f"{user_overall:.2f}")
    c2.metric("Automated score", f"{auto:.2f}")
    c3.metric("Builder's human score", f"{built_in:.2f}")

    if abs(user_overall - auto) > 0.5:
        st.warning(f"Gap of {abs(user_overall - auto):.2f} — metric may disagree with your judgment on this case.")
    else:
        st.success("Close agreement with automated score on this case.")

    st.subheader("Known limitations")
    st.markdown("""
    - **n=10** — small sample; correlation is indicative, not definitive
    - **Single rater** — no inter-rater reliability measured
    - **LLM judge bias** — may miss factual errors (e.g. email_034 wrong refund amount) or over-score polite non-answers
    - See full write-up in `results/metric_validation.md`
    """)


def tab_live_demo():
    st.markdown('<p class="main-header">⚡ Live Demo</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Paste a support email — get a RAG-grounded suggested reply</p>',
        unsafe_allow_html=True,
    )

    st.warning("Requires `GEMINI_API_KEY` in `.env`. Each run uses ~4 API calls (~20s).")

    subject = st.text_input("Subject", "Billing issue with my account")
    body = st.text_area(
        "Customer email body",
        "Hi, I was charged twice this month on invoice #INV-4421. Please refund the duplicate charge.",
        height=120,
    )
    sentiment = st.selectbox("Sentiment", ["neutral", "frustrated", "urgent", "positive"])
    tier = st.selectbox("Customer tier", ["free", "premium", "enterprise"])

    if st.button("Generate Suggested Reply", type="primary"):
        item = {
            "id": "live_demo",
            "category": "live",
            "customer_email": {"subject": subject, "body": body},
            "context": {"sentiment": sentiment, "tier": tier},
        }
        with st.spinner("Retrieving similar cases and generating reply..."):
            retriever = get_retriever()
            examples = retriever.retrieve(item)
            prompt = build_prompt(item, examples)
            reply = generate(prompt, temperature=0.7)

        st.subheader("📚 Retrieved Precedents")
        for ex in examples:
            with st.expander(f"{ex['id']} — similarity {ex['similarity']:.3f}"):
                st.markdown(f"**Subject:** {ex['customer_email']['subject']}")
                st.markdown(ex['customer_email']['body'])
                st.markdown("**Past reply:**")
                st.markdown(ex['sent_reply'])

        st.subheader("🤖 Suggested Reply")
        st.success(reply)


def main():
    try:
        replies, scores, merged = load_results()
    except FileNotFoundError:
        st.error("Run the pipeline first: `python generator/reply_generator.py` then `python evaluator/evaluate.py`")
        st.stop()

    st.sidebar.image("https://img.icons8.com/fluency/96/inbox.png", width=64)
    st.sidebar.title("Hiver Challenge")
    st.sidebar.markdown("Suggested Reply Generator + Eval System")
    st.sidebar.markdown("---")

    tab = st.sidebar.radio(
        "Navigate",
        ["Dashboard", "Explore Replies", "Metric Validation", "Live Demo"],
    )

    if tab == "Dashboard":
        tab_dashboard(scores, merged)
    elif tab == "Explore Replies":
        tab_explore(replies, merged)
    elif tab == "Metric Validation":
        tab_validation(scores)
    else:
        tab_live_demo()

    st.sidebar.markdown("---")
    st.sidebar.caption("Built with Gemini RAG + hybrid eval")


if __name__ == "__main__":
    main()
