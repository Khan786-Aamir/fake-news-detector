import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

fake_news = [
    "Government will be replaced by robots in secret operation",
    "Prime Minister admits to using time travel to win elections",
    "UN confirms aliens controlling world leaders",
    "Scientists say drinking bleach cures all diseases",
    "New pill discovered that makes humans immortal overnight",
    "Hospitals using magnetic waves to erase memories",
    "CBSE removes all exams permanently starting next year",
    "NASA hires school students to build spacecraft engines",
    "Apple releases phone that reads human thoughts",
    "Google AI becomes self aware and takes over world servers",
    "China announces teleportation technology for public",
    "US creates invisibility shield for all soldiers",
    "RBI to replace all currency with digital coins next month",
    "Interpol reveals world’s biggest criminal is a 12-year-old hacker"
]

real_news = [
    "Delhi Police files FIR against Sonia Gandhi and Rahul Gandhi in National Herald case",
    "Election Commission announces new voting guidelines for state elections",
    "Parliament passes bill to strengthen cybersecurity measures",
    "UN holds emergency meeting over rising tensions in Middle East",
    "India and Japan sign agreement on defence cooperation",
    "US President meets EU leaders to discuss climate commitments",
    "CBSE announces updated curriculum for senior secondary students",
    "IIT Delhi launches new research program on quantum computing",
    "Government increases scholarships for economically weaker students",
    "WHO warns about rising cases of respiratory infections globally",
    "AIIMS doctors perform successful heart transplant",
    "India approves new vaccine for seasonal flu prevention",
    "Sensex surges 800 points amid global market rally",
    "RBI releases new guidelines for digital payment security",
    "Government announces tax relief for small businesses",
    "ISRO successfully tests reusable launch vehicle",
    "Google introduces major update to its AI-based search engine",
    "Microsoft launches new cybersecurity tools for enterprises",
    "ED arrests businessman in connection with money laundering probe",
    "Supreme Court asks states to submit report on police reforms",
    "India wins ODI series against Australia 3-2",
    "Olympic committee announces new qualification rules",
    "IMD predicts heavy rainfall in coastal regions",
    "Government launches nationwide river-cleaning mission"
]

df_fake = pd.DataFrame({"text": fake_news, "label": 1})
df_real = pd.DataFrame({"text": real_news, "label": 0})
df = pd.concat([df_fake, df_real])

X = df["text"]
y = df["label"]

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("clf", LogisticRegression(
        class_weight="balanced",
        max_iter=2000
    ))
])

pipeline.fit(X, y)
joblib.dump(pipeline, "model.pkl")

print("model trained successfully")
