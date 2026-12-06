import html
import os

import requests
import streamlit as st

st.set_page_config(page_title="SMS and UPI Fraud Detection", page_icon="🛡️")
st.title("SMS and UPI Fraud Detection")
st.caption("Paste a message to estimate fraud risk and see which words influenced the result.")
with st.form("detector"):
    message = st.text_area("Message", max_chars=1000)
    submitted = st.form_submit_button("Analyze message", type="primary")

if submitted:
    if not message.strip():
        st.warning("Enter a message to analyze.")
        st.stop()
    try:
        with st.spinner("Checking the message…"):
            response = requests.post(os.getenv("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/") + "/predict",
                                     json={"text": message}, timeout=60)
            response.raise_for_status()
            result = response.json()
    except (requests.RequestException, ValueError):
        st.error("The prediction service is unavailable. Try again shortly.")
        st.stop()

    label, risk = st.columns(2)
    label.metric("Classification", result["classification"].title())
    risk.metric(result.get("risk_label", "Estimated fraud probability"), f'{result["fraud_risk"]:.1%}')
    if result["tactics"]:
        st.write("Likely tactics", ", ".join(item["category"].replace("_", " ") for item in result["tactics"]))
    st.subheader("Message evidence")
    st.write(result["reason"])
    text = result["masked_text"]
    pieces, position = [], 0
    for span in sorted(result["evidence"], key=lambda item: item["start"]):
        start, end = span["start"], span["end"]
        pieces.extend((html.escape(text[position:start]), "<mark>", html.escape(text[start:end]), "</mark>"))
        position = end
    pieces.append(html.escape(text[position:]))
    st.html("<p>" + "".join(pieces) + "</p>")
    if result["security_signals"]:
        st.write("Detected signals", ", ".join(result["security_signals"]))
    effects = [effect for effect in result["feature_effects"] if effect["probability_delta"] > 0.005]
    if effects:
        st.caption("Signals that raised confidence in this classification")
        for effect in sorted(effects, key=lambda item: -item["probability_delta"]):
            st.write(f'{effect["signal"].capitalize()} · {effect["probability_delta"] * 100:.1f} percentage points')
    if result["language"]["code_mixed"]:
        st.caption("Possible code-mixing detected")
    st.info(result["advice"])
