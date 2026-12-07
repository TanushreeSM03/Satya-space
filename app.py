import streamlit as st
from services.bert_service import predict_news

st.set_page_config(
    page_title="SATYA SPACE",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 SATYA SPACE")
st.subheader("Public Sentiment Intelligence & Fake News Detection Platform")

st.markdown("---")

st.header("📰 News Verification")

news_text = st.text_area(
    "Enter News Text",
    height=200,
    placeholder="Paste a news article here..."
)

if st.button("🔍 Verify News"):

    if not news_text.strip():
        st.warning("Please enter some news text.")

    else:

        with st.spinner("Analyzing with DistilBERT..."):

            result = predict_news(news_text)

        st.markdown("---")

        st.subheader("🤖 Fake News Detection Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Prediction",
                result["prediction"]
            )

        with col2:
            st.metric(
                "Confidence",
                f"{result['confidence'] * 100:.2f}%"
            )

        with col3:
            st.metric(
                "REAL Probability",
                f"{result['real_probability'] * 100:.2f}%"
            )

        st.write(
            f"**FAKE Probability:** "
            f"{result['fake_probability'] * 100:.2f}%"
        )

        if result["prediction"] == "REAL":
            st.success("✅ Model Prediction: REAL")
        else:
            st.error("⚠️ Model Prediction: FAKE")