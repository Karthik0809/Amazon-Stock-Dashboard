# AMZN Stock Forecasting & Analytics Dashboard

[![AI models](https://www.versyka.com/api/badge/Karthik0809/Amazon-Stock-Dashboard)](https://www.versyka.com/model-retirements#badge)

> A rigorous ML benchmarking study on a real equity time series — not another "run LSTM on closing prices" project. Four models compared with walk-forward validation across three tickers, SHAP interpretability, MLflow experiment tracking, and statistically validated signal backtests.

<p align="center">
  <a href="https://amazonstock-dashboard.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit" />
  </a>
  &nbsp;
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" />
  &nbsp;
  <img src="https://img.shields.io/badge/PyTorch-LSTM%20%7C%20Seq2Seq-EE4C2C?logo=pytorch&logoColor=white" />
  &nbsp;
  <img src="https://img.shields.io/badge/Deployed-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white" />
</p>

**[▸ Live App](https://amazonstock-dashboard.streamlit.app/)**

---

## Problem Statement

Most stock prediction projects stop at "I ran an LSTM and it looked good on a chart." This project asks a harder question and answers it honestly.

Equity prices are non-stationary, noisy, and close to a random walk for large-cap stocks. That makes them a *challenging* benchmark for comparing ML approaches — not because you expect to beat the market, but because the signal is weak enough that methodology flaws (data leakage, improper evaluation, no baseline) immediately show up in the numbers.

**Core question:** On a real equity time series with proper evaluation discipline, does a deep learning model (LSTM, Seq2Seq) actually outperform a well-tuned classical baseline (Linear Regression, XGBoost) — and under what conditions does each approach break down?

**Key result:** No model beat the naive "yesterday's price" baseline on MAPE — a finding consistent with weak-form market efficiency on large-cap stocks. The value of the project is in the infrastructure, evaluation discipline, and honest documentation of where each approach breaks down.

---

## Approach & Methodology

### Data
- Source: Yahoo Finance via `yfinance`, with a local CSV fallback to handle API rate limits on cloud deployments
- **7,300+ days** of daily OHLCV data for AMZN (auto-refreshed daily via GitHub Actions)
- Train/test split: strictly **chronological 80/20** — no shuffling, no future data leakage

### Feature Engineering
Built **11 technical features** from raw OHLCV:

| Feature | Description |
|---|---|
| RSI | Momentum oscillator — identifies overbought/oversold conditions |
| MACD / Signal | Trend-following momentum indicator |
| Bollinger Band Width | Measures volatility relative to recent price |
| MA Ratio (20/50) | Short vs medium-term trend relationship |
| Volume Ratio | Current vs 20-day average volume |
| 30D Rolling Volatility | Annualised standard deviation of returns |
| Price vs MA30/MA90 | Distance from moving averages (mean-reversion signal) |

### Models Compared

| Model | Type | Key Design Choice |
|---|---|---|
| Linear Regression | Baseline | Analytical confidence intervals via prediction std |
| One-Step LSTM | Deep Learning | PyTorch, trained on 5-feature sequences; residual-based confidence bands |
| Seq2Seq LSTM | Deep Learning | Encoder-Decoder architecture for direct multi-step prediction (avoids error accumulation) |
| XGBoost | Ensemble | RandomizedSearchCV hyperparameter tuning; walk-forward validation |

### Evaluation
- Metrics: RMSE, MAPE, R²
- **Rolling walk-forward validation** (252-day window, 21-day step) across **AMZN, MSFT, and GOOGL** — simulates real deployment with no future leakage
- **SHAP TreeExplainer** for feature attribution on the XGBoost model (auto-computed on page load)
- **t-test p-values** on RSI, MACD, and volume signal backtests to separate statistically significant signals from noise
- Visual actual vs. predicted overlays with strict train/test shading

---

## Key Findings

**Direction prediction results (7,300+ days, 80/20 chronological split, vs majority-class baseline):**

| Model | Horizon | Dir. Accuracy | Baseline | Edge |
|---|---|---|---|---|
| **XGBoost (high-confidence)** | **5-day** | **56.7%** | 53.0% | **+3.7pp** (69% coverage) |
| **XGBoost (all days)** | **5-day** | **54.8%** | 53.0% | **+1.9pp** |
| One-Step LSTM (returns) | 1-day | 51.4% | 48.5% naive | +2.9pp |
| XGBoost | 1-day | 51.3% | 51.5% | ≈ none |

- **The exploitable signal is at the 5-day horizon, not daily** — XGBoost achieves **56.7% directional accuracy on high-confidence predictions** (probability > 0.6), a +3.7pp edge over the majority baseline. Daily moves are near-random; weekly momentum/mean-reversion structure is real
- **Honest evaluation matters** — at the 21-day horizon raw accuracy reaches 58.6%, but the majority baseline is 59% (most months are up), so no genuine edge is claimed. Most stock-prediction portfolios miss this distinction
- **Predicting returns/direction (not prices) is the correct framing** — absolute price prediction is dominated by "carry forward"; direction is what real quant models target
- **LSTM beats the naive baseline on daily returns** — 51.4% vs 48.5%, a real but modest edge consistent with weak-form EMH
- **Training on full 7,300+ day history** (vs a 2-year window) was critical — more sequences = better generalisation
- **Confidence filtering is a practical deployment pattern** — only acting when the model is confident raises accuracy from 54.8% to 56.7% while still covering 69% of trading days

### Why Not 90%+ Accuracy Like Other Stock Prediction Projects?

Many stock prediction portfolios report 85–95% accuracy. Those numbers are almost always artifacts of broken evaluation, not better models. The four most common failure modes — all explicitly avoided here:

| Common mistake | Why it inflates accuracy | This project |
|---|---|---|
| **Random train/test split** | Shuffling time series puts future prices in the training set — the model memorizes the future | Strict chronological 80/20 split |
| **Predicting price level, not movement** | If AMZN is at $200, predicting "$201" is 99.5% "accurate" — that's just the naive baseline | Targets are returns/direction, scored against naive and majority baselines |
| **Scaler fit on full dataset** | MinMax bounds from the test period leak future information into training | Scalers fit on the train split only |
| **Cherry-picked test window** | A trending period makes "always predict up" look brilliant | Full 1,453-day test set; 21-day result rejected for failing its baseline |

For calibration: Renaissance Technologies — the most successful quantitative fund in history — built its returns on directional edges in the 51–55% range. A consistent +2–4pp edge over baseline on liquid large-cap equities is a professional-grade result; 90% would mean markets are not even weakly efficient. **If a model genuinely predicted stock direction at 85%+, it would be running a hedge fund, not sitting in a GitHub repo.**

### Why LSTM Underperforms Classical Models Here (and That's OK)

This is a known result in the quantitative finance literature. Daily OHLCV data for a single stock is:
- **Low signal-to-noise**: prices are close to a random walk (EMH)
- **Non-stationary**: volatility regimes shift; models trained on one regime struggle on another
- **Small sample for DL**: ~1,250 sequences vs millions needed to unlock LSTM capacity

A deep learning approach would be more competitive with: tick-level data, cross-sectional features (hundreds of stocks simultaneously), or alternative data (earnings transcripts, order flow). The project documents this honestly rather than cherry-picking favourable results.

### What Was Tried That Didn't Work

| Experiment | Result |
|---|---|
| 2-layer LSTM + dropout 0.3 | Higher val loss — too much regularisation for this data size |
| Bidirectional LSTM | Marginal improvement, 2× parameters, not worth RAM cost |
| Adding FinBERT sentiment as LSTM features | No improvement — daily news scores too noisy |
| Autoregressive 7-day rollout | ~15% worse MAPE vs Seq2Seq — error accumulates |
| Global MinMaxScaler (not train-only) | Data leakage — inflated test metrics; fixed to train-split-only scaling |
| XGBoost 30 CV iters on Streamlit Cloud | OOM crash on 1GB RAM; reduced to 5 iters × 3 folds |

---

## Beyond Forecasting

The dashboard also includes supporting analyses that provide context for the forecasts:

- **Risk Analytics** — Sharpe, Sortino, Max Drawdown, VaR 95%/99%, CVaR; return distribution normality testing (Shapiro-Wilk); ACF for autocorrelation structure; SHAP feature importance
- **Volatility Regime Detection** — 30D vs 90D rolling vol with high-vol period shading
- **Z-Score Anomaly Detection** — rolling 20-day window, ±2.5σ threshold flags statistically unusual price events
- **Signal Backtesting** — RSI, MACD, and volume signals backtested with t-test p-values and win rates vs the unconditional mean return
- **Feature Correlation** — Pearson correlation of all 11 indicators vs next-day returns; correlations consistent with weak-form market efficiency on large-cap stocks — a known result, not a model failure
- **News Sentiment** — Live Yahoo Finance RSS feed with FinBERT (transformer-based) sentiment scoring per article
- **Peer Comparison** — AMZN vs MSFT, GOOGL, META, AAPL, SPY normalised performance and correlation matrix

---

## Experiment Tracking (MLflow)

All training runs (**18 runs** committed in `mlruns/`) are tracked with **MLflow** under the `AMZN-Stock-Forecasting` experiment — regression models, LSTM/Seq2Seq training, walk-forward validation per ticker, and direction classifiers across three horizons. Each run logs:

| What | Details |
|---|---|
| **Parameters** | `seq_len`, `hidden_dim`, `lr`, `batch_size`, `patience`, `features` |
| **Metrics per epoch** | `train_loss`, `val_loss` (step-by-step loss curves) |
| **Final metrics** | `rmse`, `mape`, `rmse_vs_naive_pct`, `best_val_loss` |
| **Artifacts** | Model `.pth` files, prediction plots |
| **Tags** | `model_type` (classical / deep_learning / walk_forward), `ticker` |

To explore all runs locally:
```bash
mlflow ui --backend-store-uri mlruns
# opens at http://localhost:5000
```

This gives a full comparison table of LR vs LSTM vs Seq2Seq vs XGBoost across all tickers — every hyperparameter and metric side-by-side.

---

## Reproducibility

The full training pipeline is documented in [`training_notebook.ipynb`](training_notebook.ipynb):
- Data loading and EDA (return distribution, volatility regimes)
- Feature engineering with correlation analysis
- One-Step LSTM training with loss curves and early stopping
- Seq2Seq LSTM training with loss curves
- Multi-ticker walk-forward validation (AMZN, MSFT, GOOGL)
- Explicit table of experiments that were tried and discarded

To retrain models locally:
```bash
jupyter notebook training_notebook.ipynb
```

## Architecture

```
Amazon-Stock-Dashboard/
├── app.py                      # Streamlit app — all tabs, UI, caching, ML inference
├── training_notebook.ipynb     # Full training pipeline with loss curves & experiments
├── model.py                    # One-Step LSTM definition (PyTorch)
├── seq2seq_lstm.py             # Seq2Seq Encoder-Decoder architecture
├── amazon_lstm_model.pth       # Pre-trained One-Step LSTM weights
├── seq2seq_lstm.pth            # Pre-trained Seq2Seq weights
├── amazon_stock.csv            # Historical AMZN data (auto-refreshed daily via CI)
├── .github/workflows/          # GitHub Action: refresh CSV after market close daily
└── requirements.txt
```

**Data flow:**
```
yfinance API  ──▶  Feature Engineering  ──▶  MinMaxScaler  ──▶  LSTM / LR / XGBoost
     │                                                                    │
     └── (rate-limit fallback) amazon_stock.csv           Risk · Charts · Dashboard
```

---

## Engineering Notes

A few non-obvious decisions made during development:

- **Chronological train/test split** — shuffling would leak future prices into training; all splits preserve time ordering
- **LSTM autoregressive rollout fix** — multi-step rollout updates the Close feature at the correct index; an off-by-one bug caused trend inversions in early versions
- **Volatility regime batching** — initial implementation called `add_vrect()` ~500 times (once per trading day), blocking all subsequent tab renders for 10–30s; fixed by merging consecutive high-vol days into single rectangles
- **Streamlit caching strategy** — heavy functions (LSTM inference, SHAP, walk-forward, risk metrics) are `@st.cache_data(ttl=3600)` to avoid re-running on every tab click
- **XGBoost memory constraint** — `n_jobs=1` and reduced CV folds to fit within Streamlit Cloud's 1GB RAM limit

---

## Local Setup

```bash
git clone https://github.com/Karthik0809/Amazon-Stock-Dashboard.git
cd Amazon-Stock-Dashboard
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

App runs at `http://localhost:8501`

---

## Tech Stack

| Layer | Technology |
|---|---|
| App framework | Streamlit 1.58, custom CSS light theme |
| Charts | Plotly (fully interactive) |
| Deep Learning | PyTorch — LSTM, Seq2Seq Encoder-Decoder |
| Classical ML | scikit-learn — Linear Regression, Random Forest; XGBoost |
| NLP | HuggingFace Transformers (FinBERT), feedparser |
| Statistics | SciPy, StatsModels |
| Experiment Tracking | MLflow (local `mlruns/`) |
| Market Data | yfinance + CSV fallback |
| Deployment | Streamlit Cloud (free tier) |

---

## Connect

**Karthik Mulugu**
📧 karthikmulugu14@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/karthikmulugu/)
🐙 [GitHub](https://github.com/Karthik0809)

---

> ⚠️ **Disclaimer**: Educational project only. Not financial advice.
