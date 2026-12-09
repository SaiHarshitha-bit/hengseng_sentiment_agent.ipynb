# HengSeng Sentiment Price Prediction Agent

A Python pipeline that combines price data and news sentiment to predict the next-day (n+1) price for 10 assets across two exchanges, and produces a visual report.

## Assets
- **HKEX:** Tencent (0700.HK), Alibaba (9988.HK), Meituan (3690.HK), Xiaomi (1810.HK), SMIC (0981.HK)
- **KRX:** Samsung Electronics (005930.KS), SK Hynix (000660.KS), NAVER (035420.KS), Kakao (035720.KS), Hyundai Motor (005380.KS)

## What the pipeline does
1. **Prices:** 2 years of daily OHLCV from Yahoo Finance (UTC timestamps).
2. **News:** the 5 most recent articles per asset from the Exa API (last 10 days).
3. **Social (Apify):** Naver Finance discussion boards via `apify~cheerio-scraper`. See limitations.
4. **Sentiment:** multilingual keyword scoring (English, Chinese, Korean), engagement-weighted for social posts, blended 60% social / 40% news when enough social posts exist, otherwise news-only.
5. **Per-ticker output:** ticker, name, current price, sentiment, direction, position bias, support/resistance (20-day low/high).
6. **Prediction:** Ridge regression on price features (return, 5-day volatility, 3-day momentum), validated with a walk-forward `TimeSeriesSplit` (5 folds). Reports out-of-sample RMSE and directional accuracy against an "always up" baseline.
7. **Report:** `sentiment_report.html` with tables sorted by social mentions and sentiment per exchange, plus a bar chart.

## Apify actors used
| Actor ID | Purpose |
|---|---|
| `apify~cheerio-scraper` | Naver Finance board scraping |
| `apify~website-content-crawler` | LIHKG test (worked with `playwright:firefox`) |

## Setup
1. Get an Apify token and an Exa API key.
2. Set them as environment variables (or Kaggle Secrets): `APIFY_TOKEN`, `EXA_API_KEY`.
3. Install: `pip install requests pandas numpy scikit-learn plotly`
4. Run `hengseng_sentiment_agent.ipynb` top to bottom. Output: `sentiment_report.html`.

## Results
Out-of-sample directional accuracy is roughly equal to the "always up" baseline for most tickers, so the model shows no reliable edge. The n+1 predictions are small moves (under about 0.6%), and the model uses price features only. The results are reported as they are.

## Known limitations
- **Social data is incomplete.** Apify runs were blocked by the account memory limit, and Naver Finance now renders its boards with JavaScript, so the original table selector returns no posts. LIHKG returned front-page text but no per-ticker posts. As a result, social mention counts are 0 and sentiment comes from Exa news only.
- Only one social source was targeted per exchange (the brief asks for two).
- Sentiment scoring is keyword-based and noisy with only 5 news items per asset.
- Sentiment is not yet a feature in the prediction model.
- Author follower counts are not available from the scraped sources.

## Next steps
- Scrape Naver and LIHKG with Playwright (browser rendering) and add Daum / AAStocks as the second source per exchange.
- Replace keyword scoring with FinBERT or an LLM scorer.
- Build a longer daily sentiment history and add it as a model feature, then compare against the price-only model.
- Extract positions and entry levels mentioned in posts.
