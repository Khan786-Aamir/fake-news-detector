from flask import Flask, request, jsonify, render_template, redirect, session
from flask_cors import CORS
import joblib
import os
import subprocess
import sys
from werkzeug.security import generate_password_hash, check_password_hash

MODEL_PATH = "model.pkl"
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "your_secret_key"
CORS(app)

users = {}

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"]
        password = generate_password_hash(request.form["password"])
        users[username] = password
        return redirect("/login")
    return render_template("signup.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        if username in users and check_password_hash(users[username], password):
            session["user"] = username
            return redirect("/dashboard")
        return "Invalid username or password!"
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")
    return render_template("index.html")

def create_sample_data():
    import pandas as pd
    fake_data = {
        'text': [
            "Breaking: Scientists discover cure for aging using simple kitchen ingredient",
            "Government secretly controls weather to manipulate elections",
            "Local man becomes millionaire overnight using this one weird trick",
            "Study shows that drinking water is actually harmful to your health",
            "Aliens finally make contact, demand pizza delivery to space"
        ] * 200
    }
    real_data = {
        'text': [
            "Stock market shows steady growth amid economic recovery efforts",
            "New infrastructure bill passed by congress aims to improve roads",
            "Local school district receives funding for technology upgrades",
            "Weather forecast predicts mild temperatures for the weekend",
            "University researchers publish findings on renewable energy efficiency"
        ] * 200
    }
    fake_df = pd.DataFrame(fake_data)
    real_df = pd.DataFrame(real_data)
    fake_df.to_csv('fake.csv', index=False)
    real_df.to_csv('real.csv', index=False)

def load_or_create_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        if not os.path.exists('fake.csv') or not os.path.exists('real.csv'):
            create_sample_data()
        result = subprocess.run([sys.executable, 'train.py'], capture_output=True, text=True)
        if result.returncode == 0:
            return joblib.load(MODEL_PATH)
        else:
            from sklearn.pipeline import Pipeline
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            X = ['This is fake news', 'This is real news'] * 10
            y = [1, 0] * 10
            pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=100)),
                ('clf', LogisticRegression())
            ])
            pipeline.fit(X, y)
            joblib.dump(pipeline, MODEL_PATH)
            return pipeline

model = load_or_create_model()

@app.route("/")
def index():
    return redirect("/login")

@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400

    text = data["text"].lower()

    trusted_sources = [
        "pti", "ani", "reuters", "bbc", "ndtv", "india today",
        "the hindu", "hindustan times", "times of india",
        "indian express", "al jazeera", "afp", "ap news",
        "cnbc", "cnn"
    ]

    has_source = any(src in text for src in trusted_sources)

    pred = int(model.predict([text])[0])

    if not has_source:
        pred = 1

    prob = None
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba([text])[0][pred])

    return jsonify({"label": pred, "probability": prob})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
