# -----------------------------
# Imports
# -----------------------------
import streamlit as st
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# -----------------------------
# App Title
# -----------------------------
st.set_page_config(page_title="Product Review App", layout="wide")
st.title("Product Review App")
st.write("Analyze the sentiment of product reviews. You can enter single reviews or upload a CSV file.")

# -----------------------------
# Paths to your downloaded model files
# -----------------------------
MODEL_DIR = "./model_files"

# -----------------------------
# Load tokenizer & model
# -----------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    device = torch.device("cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, model, device = load_model()

# -----------------------------
# Optimized batch prediction function
# -----------------------------
def predict_sentiments_batch(texts, batch_size=16):
    sentiments = []
    probabilities = []

    total = len(texts)
    st.info(f"Predicting {total} reviews in batches of {batch_size}...")
    progress_bar = st.progress(0)

    for start_idx in range(0, total, batch_size):
        end_idx = min(start_idx + batch_size, total)
        batch_texts = texts[start_idx:end_idx]

        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)

        for pred, prob in zip(preds, probs):
            sentiment = "Positive" if pred.item() == 1 else "Negative"
            sentiments.append(sentiment)
            probabilities.append(prob[pred].item())

        progress_bar.progress(end_idx / total)

    return sentiments, probabilities

# -----------------------------
# User Input Section
# -----------------------------
st.subheader("Single Review Prediction")
single_review = st.text_area("Enter a single review here:")

if st.button("Predict Single Review"):
    if single_review.strip() == "":
        st.warning("Please enter a review.")
    else:
        sentiment, prob = predict_sentiments_batch([single_review])
        st.success(f"Prediction: {sentiment[0]} (Probability: {prob[0]:.4f})")

st.subheader("Batch Prediction via CSV Upload")
uploaded_file = st.file_uploader("Upload a CSV file with a 'review' column", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    if "review" not in df.columns:
        st.error("CSV must have a 'review' column.")
    else:
        sentiments, probabilities = predict_sentiments_batch(df["review"].tolist())
        df["Sentiment"] = sentiments
        df["Probability"] = probabilities
        st.success("Batch prediction completed!")

        # -----------------------------
        # Side-by-side layout: Table & Chart
        # -----------------------------
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Predictions Table")
            def color_sentiment(val):
                if val == "Positive":
                    return "background-color: #d4edda"
                else:
                    return "background-color: #f8d7da"
            st.dataframe(df.style.applymap(color_sentiment, subset=["Sentiment"]))

        with col2:
            st.subheader("Sentiment Distribution")
            sentiment_counts = df["Sentiment"].value_counts()
            fig, ax = plt.subplots()
            ax.bar(sentiment_counts.index, sentiment_counts.values, color=["green", "red"])
            ax.set_xlabel("Sentiment")
            ax.set_ylabel("Number of Reviews")
            ax.set_title("Sentiment Distribution")
            st.pyplot(fig)

        # -----------------------------
        # Word Clouds
        # -----------------------------
        st.subheader("Word Clouds")
        col_pos, col_neg = st.columns(2)

        positive_text = " ".join(df[df["Sentiment"]=="Positive"]["review"].tolist())
        negative_text = " ".join(df[df["Sentiment"]=="Negative"]["review"].tolist())

        if positive_text.strip():
            wordcloud_pos = WordCloud(width=400, height=300, background_color="white", colormap="Greens").generate(positive_text)
            with col_pos:
                st.markdown("**Positive Reviews Word Cloud**")
                fig_pos, ax_pos = plt.subplots()
                ax_pos.imshow(wordcloud_pos, interpolation='bilinear')
                ax_pos.axis("off")
                st.pyplot(fig_pos)

        if negative_text.strip():
            wordcloud_neg = WordCloud(width=400, height=300, background_color="white", colormap="Reds").generate(negative_text)
            with col_neg:
                st.markdown("**Negative Reviews Word Cloud**")
                fig_neg, ax_neg = plt.subplots()
                ax_neg.imshow(wordcloud_neg, interpolation='bilinear')
                ax_neg.axis("off")
                st.pyplot(fig_neg)

        # -----------------------------
        # Highlight Most Positive & Most Negative Reviews
        # -----------------------------
        st.subheader("Top Reviews")
        top_positive = df[df["Sentiment"]=="Positive"].sort_values(by="Probability", ascending=False).head(3)
        st.markdown("**Most Positive Reviews:**")
        for idx, row in top_positive.iterrows():
            st.write(f"- {row['review']} (Probability: {row['Probability']:.4f})")

        top_negative = df[df["Sentiment"]=="Negative"].sort_values(by="Probability", ascending=False).head(3)
        st.markdown("**Most Negative Reviews:**")
        for idx, row in top_negative.iterrows():
            st.write(f"- {row['review']} (Probability: {row['Probability']:.4f})")

        # -----------------------------
        # Download results
        # -----------------------------
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download predictions as CSV",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv"
        )
