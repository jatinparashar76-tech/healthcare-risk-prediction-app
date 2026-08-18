import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Load Dataset
data = pd.read_csv("dataset/product_reviews.csv")
import joblib


print("\nColumns:")
print(data.columns)

print("\nShape:")
print(data.shape)

print("\nNull Values:")
print(data.isnull().sum())

print("\nBlank Values:")
print((data == "").sum())

print("\nRows with missing values:")
print(data[data.isnull().any(axis=1)])

print("\nRows with blank Sentiment:")
print(data[data["Sentiment"] == ""])

print("\nRows with blank Category:")
print(data[data["Category"] == ""])

print("\nRows with blank Review:")
print(data[data["Review"] == ""])

# Reviews
X = data["Review"]

# Sentiment
y_sentiment = data["Sentiment"]

# Category
y_category = data["Category"]

# Convert text into numbers
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1,2),
    min_df=1
)

X_vector = vectorizer.fit_transform(X)

# Sentiment Model
sentiment_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
sentiment_model.fit(X_vector, y_sentiment)

# Category Model
category_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
category_model.fit(X_vector, y_category)

# Save Models
joblib.dump(sentiment_model, "model/sentiment_model.pkl")
joblib.dump(category_model, "model/category_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Both Models Trained Successfully!")