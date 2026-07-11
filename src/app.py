import pandas as pd

df = pd.read_csv("data/reviews.csv")

# Keep only the required columns
df = df[["Review Text", "Recommended IND"]]

# Remove missing values
df.dropna(inplace=True)

# Rename columns to match the rest of your code
df.rename(columns={
    "Review Text": "Review",
    "Recommended IND": "Sentiment"
}, inplace=True)

# Convert 0/1 labels into text labels
df["Sentiment"] = df["Sentiment"].map({
    1: "Positive",
    0: "Negative"
})

print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())
print(df.isnull().sum())


print("Before Cleaning")
print("-----------------")
print("Shape:",df.shape)

print("\nMissing Values")
print(df.isnull().sum())

df= df.dropna()

print("\nAfter Cleaning")
print("------------------")
print("Shape:",df.shape)


print("Duplicate Values")
print(df.duplicated().sum())

df= df.drop_duplicates()

print("\nAfter Removing Duplicates")
print("------------------")
print("Shape:",df.shape)



df["Review"] = df["Review"].str.lower()
df["Review"].head()
import re
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove punctuation and numbers
    text = re.sub(r'\s+', ' ', text)         # Remove extra spaces
    return text.strip()
df["Review"] = df["Review"].apply(clean_text)
df[["Review"]].head()

print(df["Review"].head())

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize

df["Tokens"] = df["Review"].apply(word_tokenize)
print(df[["Review", "Tokens"]])
df.to_csv("data/tokenized_reviews.csv", index=False)


nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

df["Filtered_Tokens"] = df["Tokens"].apply(
    lambda words: [word for word in words if word not in stop_words]
)
print(df[["Tokens", "Filtered_Tokens"]])

nltk.download('wordnet')
nltk.download('omw-1.4')
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()


df["Lemmatized_Tokens"] = df["Filtered_Tokens"].apply(
    lambda words: [lemmatizer.lemmatize(word) for word in words]
)
df["Final_Review"] = df["Lemmatized_Tokens"].apply(lambda words: " ".join(words))
print(df[["Review", "Final_Review"]])
df.to_csv("data/processed_reviews.csv", index=False)


#
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Final_Review"])
y = df["Sentiment"]
print(X.shape)
print(vectorizer.get_feature_names_out())
print(X.toarray())



from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred)




from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print(cm)
new_review = ["This product is amazing and worth every penny."]
new_review_tfidf = vectorizer.transform(new_review)
prediction = model.predict(new_review_tfidf)
print("Predicted Sentiment:", prediction[0])
new_review = ["The quality is very poor and I hate this product."]




print(df[["Review", "Final_Review", "Sentiment"]].head())
print(f"Model Accuracy: {accuracy:.2f}")
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print(results)


import matplotlib.pyplot as plt

df["Sentiment"].value_counts().plot(kind="bar")

plt.title("Sentiment Count")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
from sklearn.metrics import classification_report
import pandas as pd


report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

plt.savefig("sentiment_bargraph.png",
            dpi=300,
            bbox_inches="tight")

plt.show()

plt.show()



df["Sentiment"].value_counts().plot(kind="pie", autopct="%1.1f%%")

plt.title("Sentiment Distribution")

from sklearn.metrics import classification_report
import pandas as pd

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

plt.savefig("sentiment_piechart.png",
            dpi=300,
            bbox_inches="tight")

plt.show()

plt.show()






import pandas as pd
from sklearn.metrics import confusion_matrix

from sklearn.metrics import confusion_matrix
import pandas as pd

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Automatically get class names
labels = sorted(y.unique())

# Convert to DataFrame
cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

# Create figure
fig, ax = plt.subplots(figsize=(5,4))
ax.axis("off")

# Create table
table = ax.table(
    cellText=cm_df.values,
    rowLabels=cm_df.index,
    colLabels=cm_df.columns,
    cellLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.5, 2)

plt.title("Confusion Matrix")

plt.savefig(
    "confusion_matrix_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



from sklearn.metrics import classification_report
import pandas as pd


report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

df_report = pd.DataFrame(report).transpose()

df_report.iloc[:2, :3].plot(kind="bar")

plt.title("Precision Recall F1-score Comparison")
plt.ylabel("Score")
plt.ylim(0,1)

plt.savefig("model_metrics.png",
            dpi=300,
            bbox_inches="tight")

plt.show()


y_pred = model.predict(X_test)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------
# Model Evaluation
# -----------------------------

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Precision, Recall and F1-Score
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

# Print Results
print("========== MODEL PERFORMANCE ==========")
print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall   : {recall*100:.2f}%")
print(f"F1 Score : {f1*100:.2f}%")

# Classification Report
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# -----------------------------
# Save Confusion Matrix as PNG Table
# -----------------------------

import pandas as pd

# Automatically get labels from your dataset
labels = sorted(y.unique())

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

fig, ax = plt.subplots(figsize=(5,4))
ax.axis("off")

table = ax.table(
    cellText=cm_df.values,
    rowLabels=cm_df.index,
    colLabels=cm_df.columns,
    cellLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.4,2)

plt.title("Confusion Matrix")

plt.savefig(
    "confusion_matrix_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------
# Save Metrics Graph
# -----------------------------

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1
}

plt.figure(figsize=(6,4))

plt.bar(metrics.keys(), metrics.values())

plt.ylim(0,1)

plt.ylabel("Score")
plt.title("Model Performance Metrics")

plt.savefig(
    "model_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------
# Prediction Example
# -----------------------------

new_review = ["This product is amazing and worth every penny."]

new_review_tfidf = vectorizer.transform(new_review)

prediction = model.predict(new_review_tfidf)

print("\nSample Review:")
print(new_review[0])
print("Predicted Sentiment:", prediction[0])