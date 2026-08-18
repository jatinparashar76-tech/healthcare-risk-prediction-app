"""
Smart AI Product Review Analyzer
Developed By: jatin parashar
B.Tech computer science
Capstone Project 2026
"""

from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import time

# ----------------------------
# Initialize Flask Application
# ----------------------------
app = Flask(__name__)
app.secret_key = "jatin_secret_key"

# ----------------------------
# Load Trained Models
# ----------------------------
sentiment_model = joblib.load("model/sentiment_model.pkl")
category_model = joblib.load("model/category_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


# ----------------------------
# Home Page
# ----------------------------
@app.route("/")
def home():
    return render_template(
        "index.html",
        review=session.get("review"),
        prediction=session.get("prediction"),
        category=session.get("category"),
        confidence=session.get("confidence"),
        recommendation=session.get("recommendation"),
        summary=session.get("summary"),
        processing_time=session.get("processing_time"),
        model_name=session.get("model_name")
    )

# ----------------------------
# Prediction Page
# ----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    # Get User Review
    review = request.form["review"]

    # Start Timer
    start = time.time()

    # Convert Review into Vector
    review_vector = vectorizer.transform([review])

    # Predict Sentiment
    sentiment = sentiment_model.predict(review_vector)[0]

    # Predict Category
    category = category_model.predict(review_vector)[0]

    # Confidence Score
    confidence = sentiment_model.predict_proba(review_vector).max() * 100

    # Processing Time
    processing_time = round(time.time() - start, 4)

    # Recommendation
    if sentiment == "Positive":
        recommendation = "Highly Recommended for Purchase"
        summary = (
            f"This review has been classified as Positive under the "
            f"{category} category with a confidence score of "
            f"{round(confidence, 2)}%. The product appears suitable for purchase."
        )
    else:
        recommendation = "Purchase with Caution"
        summary = (
            f"This review has been classified as Negative under the "
            f"{category} category with a confidence score of "
            f"{round(confidence, 2)}%. Users should review the product carefully before purchasing."
        )

     # Return Result
    session["review"] = review
    session["prediction"] = sentiment
    session["category"] = category
    session["confidence"] = round(confidence, 2)
    session["recommendation"] = recommendation
    session["summary"] = summary
    session["processing_time"] = processing_time
    session["model_name"] = "TF-IDF + Logistic Regression"

    return redirect(url_for("home"))

# ----------------------------
# Run Flask App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=False)
