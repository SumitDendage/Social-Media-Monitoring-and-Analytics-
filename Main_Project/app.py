"""Flask dashboard for the social media analytics results.

Inputs are read from ../data and ../output relative to this file:
  data/influencers.csv, data/social_media_posts_meaningful.json, data/generated_text_data.txt
  output/predicted_engagement.csv, output/hashtag_counts.csv  (written by the notebook)
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
from flask import Flask, render_template, send_from_directory
from textblob import TextBlob

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

app = Flask(__name__)


def load_influencers():
    return pd.read_csv(DATA_DIR / "influencers.csv")


def load_posts():
    with open(DATA_DIR / "social_media_posts_meaningful.json", encoding="utf-8") as f:
        return pd.json_normalize(json.load(f))


def load_text_data():
    with open(DATA_DIR / "generated_text_data.txt", encoding="utf-8") as f:
        return pd.DataFrame({"text": [line.strip() for line in f if line.strip()]})


def table(df):
    return df.to_html(classes="data", index=False, border=0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/influencers")
def influencers():
    return render_template("influencers.html", influencers=table(load_influencers()))


@app.route("/sentiment")
def sentiment():
    text_data = load_text_data()
    text_data["sentiment_score"] = text_data["text"].apply(lambda t: TextBlob(t).sentiment.polarity)
    return render_template("sentiment.html", sentiment=table(text_data))


@app.route("/predictions")
def predictions():
    df = pd.read_csv(OUTPUT_DIR / "predicted_engagement.csv")
    return render_template("prediction.html", predictions=table(df))


@app.route("/hashtags")
def hashtags():
    df = pd.read_csv(OUTPUT_DIR / "hashtag_counts.csv")
    return render_template("hashtag_analysis.html", hashtags=table(df))


@app.route("/visualizations")
def visualizations():
    df = load_posts()
    df["total_engagement"] = df["likes"] + df["comments"] + df["shares"]
    by_category = df.groupby("category", as_index=False)["total_engagement"].sum()
    fig = px.bar(by_category, x="category", y="total_engagement", title="Engagement by category")
    return render_template("visualizations.html", graph_html=fig.to_html(full_html=False, include_plotlyjs="cdn"))


@app.route("/output/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)
