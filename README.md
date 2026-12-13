# Social Media Monitoring & Analytics

An analytics pipeline and Flask dashboard for social media activity: it scores the **sentiment** of posts, aggregates **engagement** by content category, ranks **hashtags**, profiles **influencers**, and predicts post engagement with a regression model — on a dataset of 10,000 posts from about 4,300 influencers.

<!-- live:start -->
[![Live demo](https://img.shields.io/badge/Live%20demo-sumitdendage--projects.netlify.app%2Fsocial--media--analytics-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://sumitdendage-projects.netlify.app/social-media-analytics/)
[![CI](https://github.com/SumitDendage/Social-Media-Monitoring-and-Analytics-/actions/workflows/ci.yml/badge.svg)](https://github.com/SumitDendage/Social-Media-Monitoring-and-Analytics-/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live demo: [sumitdendage-projects.netlify.app/social-media-analytics](https://sumitdendage-projects.netlify.app/social-media-analytics/)**

[![Screenshot of the live site](docs/screenshot.jpg)](https://sumitdendage-projects.netlify.app/social-media-analytics/)
<!-- live:end -->

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-analysis-150458?logo=pandas&logoColor=white)
![TextBlob](https://img.shields.io/badge/TextBlob-sentiment-4B8BBE)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-dashboard-000000?logo=flask&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-charts-3F4F75?logo=plotly&logoColor=white)

## What it does

| Step | Details |
|---|---|
| **Ingest** | Influencer profiles (CSV), posts with likes/comments/shares, platform, category and timestamp (JSON), and post text (TXT) |
| **Sentiment** | TextBlob polarity score (−1 to +1) for every post |
| **Engagement** | `likes + comments + shares` per post, aggregated by category with average sentiment |
| **Batch processing** | Posts are processed and saved in fixed-size batches, the pattern used for data too large for memory |
| **Influencers** | Posts joined to influencer profiles; engagement, sentiment and followers summarised by category |
| **Prediction** | Linear regression of engagement from follower count and sentiment (MSE and R² reported) |
| **Hashtags & trends** | Hashtag frequency ranking and post activity over time |
| **Dashboard** | Flask app with pages for influencers, sentiment, predictions, hashtags and an interactive Plotly chart |

## Results snapshot

From [`output/`](output):

- **Top hashtags:** `#fitness` (4,034 uses) and `#entertainment` (3,109) lead the 26 tags in the data.
- **By category:** entertainment drew the highest total engagement (~147 M interactions) with an average sentiment of about 0.25, just ahead of lifestyle (~143 M).
- `predicted_engagement.csv` holds every post with its actual and predicted engagement.

## Project structure

```text
├── social_media_analytics.ipynb   # full pipeline: load, sentiment, aggregation, model, exports
├── output/                        # results written by the notebook
│   ├── final_aggregated_results.csv
│   ├── top_influencers_by_category.csv
│   ├── hashtag_counts.csv
│   └── predicted_engagement.csv
└── Main_Project/                  # Flask dashboard
    ├── app.py
    ├── templates/
    └── static/
```

## Run it

```bash
git clone https://github.com/SumitDendage/Social-Media-Monitoring-and-Analytics-.git
cd Social-Media-Monitoring-and-Analytics-
pip install pandas numpy matplotlib seaborn plotly textblob scikit-learn flask jupyter
```

Put the three input files in a `data/` folder at the repository root (they are not stored in the repo):

```text
data/influencers.csv                    # influencer_id, name, followers, engagement_rate, platform
data/social_media_posts_meaningful.json # post_id, user_id, content, likes, shares, comments, timestamp, platform, category
data/generated_text_data.txt            # one post text per line
```

Then run the notebook to regenerate `output/`, and start the dashboard:

```bash
jupyter notebook social_media_analytics.ipynb
python Main_Project/app.py      # http://127.0.0.1:5000
```

The prediction and hashtag pages work straight away from the committed `output/` files.

## Possible extensions

Topic modelling (LDA/BERTopic) on post text, transformer-based sentiment, and streaming ingestion (Kafka/Spark) would take this from a batch notebook to a live monitoring system.

## Deployment

Live at https://sumitdendage-projects.netlify.app/social-media-analytics/, hosted on Netlify together with my other project demos.

The site is static files in [`docs/`](docs/) with no build step, so any static host can serve it: `netlify.toml` already points Netlify at `docs/`, and GitHub Pages works with *Settings → Pages → Deploy from a branch → `main` / `/docs`*.

## Author

**Sumit Dendage** · [GitHub](https://github.com/SumitDendage) · [LinkedIn](https://www.linkedin.com/in/sumit-dendage-636a50201) · [Medium](https://dendagesumitbalkrishna123.medium.com)
