import pandas as pd
import re

# ==========================
# Load Dataset
# ==========================
data = pd.read_csv("dataset/WELFake_Dataset.csv")

# Required Columns
data = data[["title", "text", "label"]]

# Missing Values
data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

# Combine Title + Text
data["text"] = data["title"] + " " + data["text"]

# Keep Required Columns
data = data[["text", "label"]]

# ==========================
# Text Cleaning
# ==========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data["text"] = data["text"].apply(clean_text)

# ==========================
# TF-IDF
# ==========================
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(data["text"])
y = data["label"]

# ==========================
# Train Test Split
# ==========================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# Logistic Regression
# ==========================
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("Model Training Completed!")

# ==========================
# Evaluation
# ==========================
from sklearn.metrics import accuracy_score, confusion_matrix

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("Confusion Matrix")
print(confusion_matrix(y_test, y_pred))

# ==========================
# User Input
# ==========================
news = input("\nEnter News:\n")

news = clean_text(news)

news_vector = vectorizer.transform([news])

prediction = model.predict(news_vector)

prob = model.predict_proba(news_vector)

print("\nPrediction Value:", prediction[0])
print("Probability:", prob)

# ==========================
# Final Result
# ==========================
if prediction[0] == 1:
    print("\nPrediction : Fake News")
else:
    print("\nPrediction : True News")
    