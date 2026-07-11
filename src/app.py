import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -------------------------------
# Download NLTK Resources
# -------------------------------
import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
 
 nltk.download("punkt_tab")
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# -------------------------------
# Streamlit Page
# -------------------------------
st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

st.title("🛍️ Product Review Sentiment Analysis")
st.write("This application predicts whether a product review is Positive or Negative using Machine Learning.")

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("data/reviews.csv")

df = df[["Review Text", "Recommended IND"]]

df.dropna(inplace=True)

df.rename(
    columns={
        "Review Text": "Review",
        "Recommended IND": "Sentiment"
    },
    inplace=True
)

df["Sentiment"] = df["Sentiment"].map(
    {
        1: "Positive",
        0: "Negative"
    }
)

df.drop_duplicates(inplace=True)

# -------------------------------
# Text Cleaning
# -------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["Review"] = df["Review"].apply(clean_text)

# -------------------------------
# Tokenization
# -------------------------------

df["Tokens"] = df["Review"].apply(word_tokenize)

# -------------------------------
# Stopword Removal
# -------------------------------

stop_words = set(stopwords.words("english"))

df["Filtered_Tokens"] = df["Tokens"].apply(
    lambda words: [
        word for word in words
        if word not in stop_words
    ]
)

# -------------------------------
# Lemmatization
# -------------------------------

lemmatizer = WordNetLemmatizer()

df["Lemmatized_Tokens"] = df["Filtered_Tokens"].apply(
    lambda words: [
        lemmatizer.lemmatize(word)
        for word in words
    ]
)

df["Final_Review"] = df["Lemmatized_Tokens"].apply(
    lambda words: " ".join(words)
)

# -------------------------------
# TF-IDF Feature Extraction
# -------------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Final_Review"])

y = df["Sentiment"]

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------
# Logistic Regression Model
# -------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------------------------------
# Model Performance
# -------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.header("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy*100:.2f}%")
col2.metric("Precision", f"{precision*100:.2f}%")
col3.metric("Recall", f"{recall*100:.2f}%")
col4.metric("F1 Score", f"{f1*100:.2f}%")

st.write("---")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

st.subheader("Classification Report")

st.dataframe(
    pd.DataFrame(report).transpose().round(2),
    use_container_width=True
)

st.write("---")

# ==========================================
# SENTIMENT DISTRIBUTION BAR CHART
# ==========================================

st.subheader("Sentiment Count")

fig1, ax1 = plt.subplots(figsize=(6,4))

df["Sentiment"].value_counts().plot(
    kind="bar",
    ax=ax1
)

ax1.set_xlabel("Sentiment")
ax1.set_ylabel("Count")
ax1.set_title("Sentiment Count")

st.pyplot(fig1)

fig1.savefig(
    "sentiment_bargraph.png",
    dpi=300,
    bbox_inches="tight"
)

st.write("---")

# ==========================================
# PIE CHART
# ==========================================

st.subheader("Sentiment Distribution")

fig2, ax2 = plt.subplots(figsize=(6,6))

df["Sentiment"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    ax=ax2
)

ax2.set_ylabel("")
ax2.set_title("Sentiment Distribution")

st.pyplot(fig2)

fig2.savefig(
    "sentiment_piechart.png",
    dpi=300,
    bbox_inches="tight"
)

st.write("---")

# ==========================================
# CONFUSION MATRIX TABLE
# ==========================================

st.subheader("Confusion Matrix")

labels = sorted(y.unique())

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

st.table(cm_df)

fig3, ax3 = plt.subplots(figsize=(5,4))

ax3.axis("off")

table = ax3.table(
    cellText=cm_df.values,
    rowLabels=cm_df.index,
    colLabels=cm_df.columns,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.4,2)

plt.title("Confusion Matrix")

st.pyplot(fig3)

fig3.savefig(
    "confusion_matrix_table.png",
    dpi=300,
    bbox_inches="tight"
)

st.write("---")

# ==========================================
# MODEL METRICS GRAPH
# ==========================================

st.subheader("Model Performance Graph")

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

fig4, ax4 = plt.subplots(figsize=(6,4))

ax4.bar(
    metrics.keys(),
    metrics.values()
)

ax4.set_ylim(0,1)

ax4.set_ylabel("Score")

ax4.set_title("Model Performance")

st.pyplot(fig4)

fig4.savefig(
    "model_metrics.png",
    dpi=300,
    bbox_inches="tight"
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Product Review Sentiment Analysis")

st.sidebar.markdown("""
This application uses **Machine Learning** and **Natural Language Processing (NLP)** to classify customer product reviews into:

- 😀 Positive
- 😞 Negative

Model Used:
- Logistic Regression

Feature Extraction:
- TF-IDF
""")

# ==========================================
# DATASET PREVIEW
# ==========================================

st.header("Dataset Preview")

if st.checkbox("Show Dataset"):
    st.dataframe(df.head(20), use_container_width=True)

# ==========================================
# DATASET INFORMATION
# ==========================================

st.header("Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Reviews", len(df))

with col2:
    st.metric("Features", len(df.columns))

st.write("Sentiment Distribution")

st.dataframe(
    df["Sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Count"),
    use_container_width=True
)

st.write("---")

# ==========================================
# REVIEW PREDICTION
# ==========================================

st.header("Predict Review Sentiment")

review = st.text_area(
    "Enter a product review",
    height=150,
    placeholder="Example: This product is amazing and worth every penny."
)

# ==========================================
# PREDICT BUTTON
# ==========================================

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        review = clean_text(review)

        tokens = word_tokenize(review)

        tokens = [
            word
            for word in tokens
            if word not in stop_words
        ]

        tokens = [
            lemmatizer.lemmatize(word)
            for word in tokens
        ]

        final_review = " ".join(tokens)

        review_vector = vectorizer.transform([final_review])

        prediction = model.predict(review_vector)[0]

        if prediction == "Positive":

            st.success("😊 Positive Review")

        else:

            st.error("😞 Negative Review")

# ==========================================
# SAMPLE REVIEWS
# ==========================================

st.write("---")

st.subheader("Try Sample Reviews")

sample_positive = "This product is amazing and worth every penny."

sample_negative = "The quality is very poor and I hate this product."

col1, col2 = st.columns(2)

with col1:
    st.info(sample_positive)

with col2:
    st.info(sample_negative)
    
    
# ==========================================
# DOWNLOAD PROCESSED DATASET
# ==========================================

st.write("---")
st.header("Download Files")

processed_csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Processed Dataset",
    data=processed_csv,
    file_name="processed_reviews.csv",
    mime="text/csv"
)

# ==========================================
# DOWNLOAD CLASSIFICATION REPORT
# ==========================================

report_csv = report_df.to_csv(index=True).encode("utf-8")

st.download_button(
    label="📄 Download Classification Report",
    data=report_csv,
    file_name="classification_report.csv",
    mime="text/csv"
)

# ==========================================
# MODEL INFORMATION
# ==========================================

st.write("---")

with st.expander("Model Information"):

    st.write("### Algorithm")
    st.write("Logistic Regression")

    st.write("### Feature Extraction")
    st.write("TF-IDF Vectorizer")

    st.write("### Train-Test Split")
    st.write("80% Training Data")
    st.write("20% Testing Data")

    st.write("### NLP Techniques")
    st.write("- Lowercase Conversion")
    st.write("- Text Cleaning")
    st.write("- Tokenization")
    st.write("- Stopword Removal")
    st.write("- Lemmatization")

# ==========================================
# FOOTER
# ==========================================

st.write("---")

st.markdown(
    """
    <div style="text-align:center">
        <h4>Product Review Sentiment Analysis</h4>
        <p>Developed using Python, NLP, Scikit-learn and Streamlit</p>
        <p><b>Author:</b> Eraiyaval Hariharan</p>
    </div>
    """,
    unsafe_allow_html=True
)