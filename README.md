# Zippto Night Owl
Night delivery profitability: cleaning pipeline, 12 SQL answers, unit economics, A/B test, Streamlit dashboard.

## Run
    pip install -r requirements.txt
    python pipeline.py        # needs the dataset in data/raw/ (not committed)
    python -m pytest -q
    streamlit run app.py

## Deploy
Push this folder to GitHub, then on share.streamlit.io choose Create app, pick the repo and `app.py`, and Deploy.

## Rules and limits
UTC rows end in `Z`; duplicates are one per order_id + status; margin follows `cost_sheet.json` and excludes refunds.
Only aggregates are committed. Store cost under a group filter is apportioned by night-order share.
