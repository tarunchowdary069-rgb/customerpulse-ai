"""Self-contained Streamlit dashboard for customer feedback analysis."""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model_service import SentimentServiceError
from app.streamlit_service import (
    analyze_feedback,
    analyze_feedback_csv,
    get_configured_access_token,
    get_dashboard_data,
    is_valid_access_token,
)


st.set_page_config(page_title="CustomerPulse AI", page_icon="📊", layout="wide")
st.title("CustomerPulse AI")
st.caption("Understand customer feedback with local transformer sentiment analysis.")

try:
    configured_token = get_configured_access_token(st.secrets, os.environ)
except StreamlitSecretNotFoundError:
    configured_token = get_configured_access_token({}, os.environ)

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

with st.sidebar:
    st.subheader("Sign in")
    token_input = st.text_input("Access token", type="password")
    if st.button("Sign in", width="stretch"):
        if not configured_token:
            st.error(
                "Set CUSTOMERPULSE_ACCESS_TOKEN in Streamlit secrets or the environment."
            )
        elif not token_input:
            st.error("Enter your access token.")
        elif is_valid_access_token(token_input, configured_token):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("A valid access token is required.")
    if st.session_state.authenticated and st.button("Sign out", width="stretch"):
        st.session_state.authenticated = False
        st.rerun()

if not st.session_state.authenticated:
    st.info("Sign in with the configured access token to view and analyze feedback.")
    st.stop()

try:
    records, metrics = get_dashboard_data()
except OSError as exc:
    st.error(f"Could not read the feedback history: {exc}")
    st.stop()

counts = metrics["sentiment_counts"]
metric_columns = st.columns(5)
metric_columns[0].metric("Feedback analyzed", metrics["total_feedback"])
metric_columns[1].metric("Positive", counts["positive"])
metric_columns[2].metric("Neutral", counts["neutral"])
metric_columns[3].metric("Negative", counts["negative"])
metric_columns[4].metric("Average confidence", f"{metrics['average_confidence']:.1%}")

left, right = st.columns(2)
with left:
    st.subheader("Analyze feedback")
    with st.form("single_feedback"):
        text = st.text_area("Customer feedback", max_chars=10_000)
        submitted = st.form_submit_button("Analyze sentiment", type="primary")
    if submitted:
        try:
            analyze_feedback(text)
            st.success("Feedback analyzed and saved.")
            st.rerun()
        except (ValueError, SentimentServiceError, OSError) as exc:
            st.error(str(exc))

with right:
    st.subheader("Upload feedback CSV")
    st.caption("CSV must include a `text` or `feedback` column; up to 500 rows and 5 MB.")
    upload = st.file_uploader("Choose a CSV file", type=["csv"])
    if upload and st.button("Analyze uploaded feedback"):
        try:
            results = analyze_feedback_csv(upload.getvalue())
            st.success(f"Analyzed and saved {len(results)} feedback records.")
            st.rerun()
        except (ValueError, SentimentServiceError, OSError) as exc:
            st.error(str(exc))

st.subheader("Sentiment distribution")
chart_data = pd.DataFrame(
    {"Sentiment": list(counts.keys()), "Feedback count": list(counts.values())}
)
st.bar_chart(chart_data, x="Sentiment", y="Feedback count", color="Sentiment")

st.subheader("Recent feedback")
if records:
    history = pd.DataFrame(records)
    display_history = history.copy()
    display_history["confidence"] = display_history["confidence"].astype(float).map(
        lambda value: f"{value:.1%}"
    )
    st.dataframe(
        display_history[["created_at", "text", "sentiment", "confidence"]],
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download feedback history",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="customerpulse_feedback.csv",
        mime="text/csv",
    )
else:
    st.info("No feedback has been analyzed yet.")
