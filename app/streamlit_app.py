"""Streamlit dashboard for authenticated customer feedback analysis."""

import hmac
import os

import httpx
import pandas as pd
import streamlit as st


API_URL = os.getenv("CUSTOMERPULSE_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="CustomerPulse AI", page_icon="📊", layout="wide")
st.title("CustomerPulse AI")
st.caption("Understand customer feedback with local transformer sentiment analysis.")


def api_request(
    method: str,
    path: str,
    token: str,
    **kwargs: object,
) -> httpx.Response:
    try:
        response = httpx.request(
            method,
            f"{API_URL}{path}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=30.0,
            **kwargs,
        )
        response.raise_for_status()
        return response
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        raise RuntimeError(
            f"API returned HTTP {exc.response.status_code}: {detail}"
        ) from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not connect to the API at {API_URL}.") from exc


if "access_token" not in st.session_state:
    st.session_state.access_token = ""

with st.sidebar:
    st.subheader("Sign in")
    token_input = st.text_input("Access token", type="password")
    if st.button("Sign in", use_container_width=True):
        if not token_input:
            st.error("Enter your access token.")
        else:
            try:
                api_request("GET", "/feedback", token_input, params={"limit": 1})
                st.session_state.access_token = token_input
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))
    if st.session_state.access_token and st.button("Sign out", use_container_width=True):
        st.session_state.access_token = ""
        st.rerun()

token = st.session_state.access_token
if not token:
    st.info("Sign in with the configured access token to view and analyze feedback.")
    st.stop()

try:
    records = api_request("GET", "/feedback", token).json()
    metrics = api_request("GET", "/analytics", token).json()
except RuntimeError as exc:
    st.error(str(exc))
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
            api_request("POST", "/feedback", token, json={"text": text})
            st.success("Feedback analyzed and saved.")
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))

with right:
    st.subheader("Upload feedback CSV")
    st.caption("CSV must include a `text` or `feedback` column; up to 500 rows and 5 MB.")
    upload = st.file_uploader("Choose a CSV file", type=["csv"])
    if upload and st.button("Analyze uploaded feedback"):
        try:
            response = api_request(
                "POST",
                "/feedback/upload",
                token,
                files={"file": (upload.name, upload.getvalue(), "text/csv")},
            )
            st.success(f"Analyzed and saved {len(response.json())} feedback records.")
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))

st.subheader("Sentiment distribution")
chart_data = pd.DataFrame(
    {"Sentiment": list(counts.keys()), "Feedback count": list(counts.values())}
)
st.bar_chart(chart_data, x="Sentiment", y="Feedback count", color="Sentiment")

st.subheader("Recent feedback")
if records:
    table = pd.DataFrame(records)
    table["confidence"] = table["confidence"].astype(float).map(lambda value: f"{value:.1%}")
    st.dataframe(
        table[["created_at", "text", "sentiment", "confidence"]],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No feedback has been analyzed yet.")
