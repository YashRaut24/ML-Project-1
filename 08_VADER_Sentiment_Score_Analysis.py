import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

data = pd.read_csv("Code_4.csv")

sia = SentimentIntensityAnalyzer()

def get_score(text):
    ps = sia.polarity_scores(text)
    return ps

data["ps"] = data["review"].apply(get_score)
print(data)

def get_label(ps):
    score = ps["compound"]
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    else:
        return "neutral"

data["result"] = data["ps"].apply(get_label)
print(data)

data.to_csv("Book1.csv")
