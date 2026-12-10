# Measurement triangle

A worked example of the three ways to measure marketing: attribution, experiments and marketing mix modelling (MMM), built on synthetic data where the true effect of every channel is known.

**Status: in progress.** The data is synthetic. No real customer or company data is used.

## Why
Each method answers "what did marketing cause?" differently, and they disagree. Because the data here is simulated from known causes, each method can be scored against the truth.

## The data
`data_gen/generate.py` simulates two years of a UK subscription product:

| Table | What it holds |
|---|---|
| `touchpoints` | One row per ad impression, click or visit, for users who accepted tracking |
| `conversions` | Trials and paid subscriptions, for all users |
| `app_installs` | App installs in the style of a mobile measurement partner export |
| `daily_spend` | Spend, impressions and clicks by day, channel and region |
| `geo_test` | A regional holdout test on paid social |

`seeds/channel_map.csv` maps `utm_medium` and the first word of `utm_campaign` to a channel.

## Run it
```
uv sync
uv run python data_gen/generate.py      # writes data/raw/*.csv and data_gen/truth.yml
uv run python data_gen/load_duckdb.py   # loads them into warehouse.duckdb, schema raw
```

## Contents
- [ ] dbt project: staging, conversion paths, tests, docs
- [ ] Rule-based attribution in SQL: last click, first click, linear, position-based, time decay
- [ ] The same in Python, with tests
- [ ] Markov chain attribution
- [ ] Comparison of every model with the truth
- [ ] Geo holdout analysis (difference-in-differences)
- [ ] Marketing mix model
- [ ] Recommendation: where to move the next £1m
