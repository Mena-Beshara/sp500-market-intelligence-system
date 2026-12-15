![S&P 500 daily log returns against 21-day rolling volatility](reports/figures/sp500_log_returns_with_vol.png)

*Daily S&P 500 log returns with 21-day rolling volatility. The shaded bands mark the 2008 financial crisis and the 2020 COVID crash. Calm and turbulent periods cluster, which is why this system forecasts volatility rather than direction.*

# S&P 500 Market Intelligence System

*A quantitative decision-support system for S&P 500 market risk.*

The system exists to answer one question each week: given everything it knows today, what should I review before this week's allocation decision? It forecasts next-day volatility with a GJR-GARCH model, classifies the volatility regime, flags days the model did not expect, and combines all three in a Daily Market Risk Report that also tests its own forecasts against what happened. The report informs the decision. It does not make it, and the system produces no buy or sell signals.

The work runs across eight sequential Jupyter notebooks, NB01 to NB08, with walk-forward evaluation. Every statistic in this README comes from runs on data as of 2026-09-25 and traces to `data/locked_metrics.json` or to an executed notebook output.

## Project snapshot

| Item | Detail |
|---|---|
| Asset | S&P 500 index (`^GSPC`), daily prices and volume from Yahoo Finance |
| Sample | 2000-01-03 to 2026-09-25: 6,721 daily log returns, and a 6,441-row modelling frame from 2001-02-13 after feature warm-up |
| Forecast target | Next-day volatility, scored against the absolute daily log return |
| Production model | GJR-GARCH(1,1,1) with skewed Student's t innovations, selected by AIC |
| Evaluation | Walk-forward over the final 252 trading days, refit every 21 days on an expanding window |
| Status | All notebooks run on the skewed model, chosen on the days before the test window. NB08's VaR backtest passes at 95% and 99% |

## Current status

The change of production model is complete. NB08's VaR backtest rejected the earlier symmetric Student's t model at both the 95% and 99% levels, and in NB05's symmetric fit **49** standardised residuals fell below the lower 0.5% cut-off against **6** above the upper one (binomial p < **0.0001**), so I added a skewed Student's t as a fifth candidate in NB05. The project's AIC rule, applied to the **6,189** days before the test window, selected it. NB05 to NB08 now run on the skewed model, NB08 reads the model and its distribution from NB05 instead of typing them in, and its VaR backtest passes at both levels, so the monitoring status is OK.

## What the system produces

NB08 refits the production model on the full sample, classifies the regime and assembles the Daily Market Risk Report, which it exports to [`reports/risk_report.json`](reports/risk_report.json). This excerpt is the last NB08 run, as of 2026-09-25:

```text
Daily Market Risk Report, as of 2026-09-25 (excerpt)

Model                   GJR-GARCH(1,1,1), skewed Student's t
Next-day volatility     0.6384% daily, 10.13% annualised
Historical percentile   24th
Regime                  Calm, 0.05 percentage points below the Normal threshold
Trend                   falling against 1 week ago and 1 month ago
Daily VaR               1.0552% at 95%, 1.7227% at 99%
Anomaly check           no flag, standardised residual +0.73 (1% cut-offs -3.214 and +2.618)
VaR backtest            consistent at 95% and at 99%
Monitoring status       OK
Allocation multiplier   1.0x (Calm)
```

The full report also splits the forecast into its GARCH terms and carries the calibration and monitoring checks. It reads NB07's anomaly flag and z-score for the latest session, and stops with an error if NB07's file, a column or the date is missing, rather than publishing a report without the check. The weekly contribution is sized by the regime observed on the previous Friday, so the signal never uses the week it sizes. The investor also records the intended contribution in a decision log before opening the report, which makes the gap between intention and action measurable.

## How the pipeline fits together

```mermaid
flowchart LR
    Y["Yahoo Finance ^GSPC"] --> N01["01 Data preparation"]
    N01 --> N02["02 Diagnostics"]
    N01 --> N03["03 Features"]
    N02 --> N03
    N03 --> N04["04 Return baselines"]
    N03 --> N05["05 Volatility models"]
    N03 --> N06["06 Deep learning"]
    N05 --> N06
    N01 --> N07["07 Anomaly detection"]
    N05 --> N07
    N03 --> N08["08 Risk report"]
    N07 --> N08
    N08 --> R["Daily Market Risk Report"]
```

| Notebook | Question it answers | Main output |
|---|---|---|
| [01 Data preparation and EDA](notebooks/01_data_preparation_eda.ipynb) | Is the price history complete and clean? | Log returns validated against the NYSE calendar, with drawdown and volatility history |
| [02 Statistical diagnostics](notebooks/02_statistical_diagnostics.ipynb) | Are returns normal and independent, with constant variance? | Skewness, kurtosis, Jarque-Bera, ACF and PACF, Ljung-Box and ARCH-LM tests |
| [03 Feature engineering](notebooks/03_feature_engineering.ipynb) | Which inputs follow from the diagnostics? | A 66-column modelling frame of lags, rolling statistics, technical indicators, calendar and regime features |
| [04 Baseline forecasting](notebooks/04_Baseline_Forecasting_Models.ipynb) | Can classical models forecast daily returns? | ARIMA, SARIMA and Prophet against historical-mean, naive and zero-return benchmarks |
| [05 Volatility forecasting](notebooks/05_volatility_forecasting.ipynb) | Can GARCH-family models forecast volatility? | Production specification by AIC, walk-forward evaluation and the regime classifier |
| [06 Deep learning comparison](notebooks/06_deep_learning_comparison.ipynb) | Do LSTM or MLP networks beat GARCH? | A three-seed walk-forward on the same test window |
| [07 Anomaly detection](notebooks/07_anomaly_detection.ipynb) | Which days surprised the model? | A daily anomaly flag and z-score |
| [08 Risk intelligence output](notebooks/08_risk_intelligence_output.ipynb) | What should I review before this week's decision? | The Daily Market Risk Report, VaR backtest and monitoring status |

Each notebook has a Markdown export in [`docs/`](docs/) with every executed output, readable without running anything. Data moves between notebooks as Parquet files and statistics through `data/locked_metrics.json`, one block per notebook. Notebook prose follows the same rule: statistics are rendered from live values with `display(Markdown(f"..."))`, so the text moves with the numbers on a rerun.

## Key findings

### Daily returns are stationary, fat-tailed and volatility-clustered

Across **6,721** daily log returns from 2000-01-04 to 2026-09-25, the ADF statistic of **-19.48** (p < **0.0001**, 18 lags) rejects a unit root. The distribution is far from normal: skewness **-0.3487**, excess kurtosis **10.6850** and Jarque-Bera **32,055.27** (p < **0.0001**). Engle's ARCH-LM test at 10 lags returns **1,795.28** (p < **0.0001**), so variance clusters, and that clustering is the structure the rest of the system models. The deepest drawdown reached **-56.78%** on 2009-03-09, and the largest one-day fall was a log return of **-12.77%** on 2020-03-16.

### Return forecasts do not beat the historical mean

On an 80/20 chronological split, with **1,289** test days from 2021-08-06 to 2026-09-25, ARIMA(1,0,1) scored an RMSE of **0.010616** against **0.010616** for the historical mean. The relative gap of **9.59e-06** sits below the 1e-4 margin NB04 sets for a tie. SARIMA(1,0,1)(1,0,1,5), which adds a five-session seasonal term, scored **0.010623**, Prophet **0.010665** and a walk-forward ARIMA **0.010665**; none did better. I read this null result as consistent with weak-form efficiency, and it moved the forecasting target from returns to volatility.

### GJR-GARCH beats persistence, and its lead over EWMA is not significant

NB05 fits five specifications in sequence, each changing one assumption: ARCH(1), GARCH(1,1) with Normal and then Student's t innovations, and GJR-GARCH(1,1,1) with Student's t and then skewed Student's t. The choice is made on the **6,189** days before the test window (2001-02-13 to 2025-09-24), so it uses none of the days the forecasts are scored on. AIC selects the skewed model there, **69.15** points ahead of the symmetric one, and the full-sample fits rank all five in the same order (**74.08** points between the top two). Its skew parameter is λ = **-0.1496** (p < **0.0001**), so large falls are more likely than large rises of the same size, and η = **7.49** sets its tail thickness.

Over the final 252 trading days (2025-09-25 to 2026-09-25), refit every 21 days on an expanding window, the selected model's RMSE of **0.005236** is **30.8%** below the persistence benchmark's **0.007562**, and a Diebold-Mariano test with Newey-West variance returns **5.510** (p < **0.0001**). Against EWMA with the RiskMetrics decay factor of 0.94, the industry-standard naive forecast, its RMSE is **2.42%** lower than EWMA's **0.005366**, but the difference is not significant at 5% (Diebold-Mariano **1.768**, p = **0.0770**). Including the model's mean return in the forecast, a side check NB05 runs on the same walk-forward, changes these only slightly: **30.7%** below persistence and **2.41%** below EWMA (p = **0.0790**). QLIKE ranks the two the same way, **1.6354** against **1.6963**, and again the difference is not significant (Diebold-Mariano **1.617**, p = **0.1059**). RMSE scores each forecast as an expected absolute return, converted from the forecaster's standard deviation with its own distribution's factor, and QLIKE scores the variance forecasts directly. The symmetric runner-up scores **0.005233**, **0.06%** better than the winner. The two share a variance specification and differ in the tails, which a test dominated by typical days barely reaches, so the tail comparison falls to the VaR backtest in NB08.

The asymmetry term is γ = **0.2089** (p < **0.0001**) while α sits at its lower bound of zero. That is a boundary solution, where standard errors lose their usual meaning. Taken at face value, only negative shocks feed next-day variance through the shock term, the asymmetry usually called the leverage effect. Persistence is **0.9949**, computed under the skewed t as α + γ·E[Z²; Z < 0] + β. The weight E[Z²; Z < 0] = **0.5496** is the average over all days after squaring negative surprises and counting other days as zero. A large negative surprise contributes more than a small one. That puts the half-life of a volatility shock at about **137** trading days: half of a shock's extra variance is still there more than six months later. It is a model estimate, and with persistence this close to 1, small changes in the parameters move it a lot. NB08 checks this weight a second way, against a million shocks simulated from the fitted distribution. NB05 runs its residual tests on the symmetric fit, which has the same variance specification: ARCH-LM at 20 lags on the standardised residuals returns **18.44** (p = **0.5582**), so the variance equation absorbs the clustering found in NB02.

The regime classifier cuts the selected model's full-sample annualised conditional volatility at its 25th, 75th and 95th percentiles (**10.18%**, **19.31%** and **33.79%**) into Calm, Normal, Stress and Crisis. Validation checks that the labels land on the right episodes: **85%** of days in the COVID window (2020-02-15 to 2020-04-30) classify as Crisis, against 5% by construction, and **68%** of 2022 trading days classify as Stress or Crisis, against 25%.

### No network beats GARCH on any seed

NB06 runs an LSTM (32 units, 5,537 parameters) and a feed-forward MLP (64 hidden units, 13,569 parameters) through the same 252-day walk-forward, on ten features with a 21-day lookback, repeated over seeds 42, 43 and 44. Against GARCH's RMSE of **0.005236**, from 6 estimated parameters besides the constant mean, the LSTM scored **0.005350** to **0.005407** across the three seeds: **2.2%** to **3.3%** higher, beyond the 1% materiality threshold on every seed. The MLP scored **0.007379** to **0.007608**. On MAE the primary-seed LSTM is **2.8%** lower than GARCH (**0.003894** against **0.004005**), and GARCH's RMSE falls inside the LSTM's 95% block-bootstrap interval of **0.004561** to **0.006174** (GARCH's own interval is **0.004475** to **0.006030**). A paired Diebold-Mariano test on NB05's exported forecasts does not separate the two: GARCH has the lower squared error on all three seeds, but the gap is not significant on any of them (primary seed **-1.090**, p = **0.2756**; the other seeds p = **0.1960** and **0.3267**; a negative value favours GARCH). Against the MLP, GARCH is significantly more accurate (Diebold-Mariano **-6.898**, p < **0.0001**). Against persistence, the LSTM's RMSE is **29.2%** lower (Diebold-Mariano **5.857**, p < **0.0001**), while the MLP's **1.7%** improvement is not significant (Diebold-Mariano **0.401**, p = **0.6886**).

Earlier runs seeded NumPy and TensorFlow but not Python's random module, which Keras 3 uses to seed weight initialisation and dropout, so each run started from different weights and every seed's score moved between runs. Each refit is now seeded through all three, and four runs with the same training code agreed on every exported result apart from run times. What remains is the choice of seed: LSTM RMSE spans **1.06%** across the three seeds, and nothing in the data says which seed to report. GARCH had lower RMSE on every seed, though not by a significant margin, has no seed to choose, and each of its parameters maps to a financial mechanism, so it remains the production model. The MLP was included as a control for whether the features alone carry the signal, but its calibration slope of **-0.064** means its forecasts did not rise with realised moves, so the LSTM's significant lead over it (Diebold-Mariano **7.498**, p < **0.0001**) shows which forecasts were better, not why.

### Anomaly flags measure model surprise

NB07 now runs on the skewed model. It flags days whose standardised residual falls beyond a cut-off in either tail of the skewed Student's t, with the shape taken from NB05's production fit: **-3.214** and **+2.618** at 1%, **-2.143** and **+1.836** at 5%. At 1%, **67** of **6,721** days are flagged against **67.2** expected, and exact binomial tests reject neither the pooled rate (p = **1.0000**) nor either tail: **43** falls against **33.6** expected (p = **0.1183**) and **24** rises (p = **0.1002**). At 5%, the count is **326** against **336.1** (p = **0.5949**). The 1% flags still lean to falls: **64.2%** sit below the lower cut-off, and a test of an even split rejects (p = **0.0271**), so the fitted skew does not fully account for the imbalance between falls and rises.

Only **3** of the 67 flags fall inside the three stress windows (the 2008 financial crisis, the COVID crash and the 2022 rate-hike onset), in line with the **4.8%** of trading days those windows cover (p = **1.0000**). The flag therefore measures model surprise, and crisis identification stays with the regime classifier. Two further checks qualify it. The flag rate differs across volatility regimes (chi-square = **15.14**, 3 degrees of freedom, p = **0.0017**): Calm days are flagged **30** times against **16.8** expected (p = **0.0029**), so the nominal 1% rate is approximate. The flags do not cluster in time (Ljung-Box at 21 lags, Q = **14.81**, p = **0.8322**).

### The risk report audits itself, and the VaR now passes

NB08 refits the production model on the full sample, classifies the regime, computes parametric VaR from the skewed Student's t quantiles and backtests it over **6,441** days. The 95% VaR was breached on **342** days against **322.1** expected, a rate of **5.31%** (Kupiec LR = **1.28**, p = **0.259**). The 99% VaR was breached on **68** days against **64.4**, a rate of **1.06%** (LR = **0.20**, p = **0.656**). Neither level rejects. Under the earlier symmetric Student's t, the same backtest gave **407** and **93** breaches and rejected at both levels (p < **0.0001** and p = **0.0008**), so the skewed tails fixed the understated downside risk the backtest had found.

The point forecast passes its checks too: the forecast bias is **-0.8%** of the mean absolute return, the Mincer-Zarnowitz slope (actual moves regressed on forecasts, where 1 means well scaled) is **1.000**, and the worst gap between nominal and actual coverage in the probability integral transform is **1.1%**. The earlier run's bias of **-19.2%** and slope of **0.850** came almost entirely from a units error. Multiplying volatility by E|Z| gives the expected size of a surprise around the mean. NB08 also accounts for the mean when forecasting the size of the whole return. The old formula already gave E|Z| for the standardised Student's t, and the code then multiplied it by the square root of ν/(ν−2), which undid that standardisation: it used **0.9025**, the value for the unstandardised t, where the standardised one is **0.7573**, **19.2%** too large. Correcting the factor alone, on the old symmetric model, brings the bias under **1%** and the slope to about **1.01** (a refit run on 14 Dec 2026, not yet saved in this repository). NB08 now takes the factor from the fitted skewed distribution itself, **0.7631**, checks it against the same million simulated shocks, and forecasts the expected size of the whole return, μ + σZ, so the model's mean return is included. The monitoring section turns each validation metric into a stay-in-service band, and all five sit inside their bands, so the status is OK. These checks use full-sample parameters, so they test the model's specification rather than a live record (see [Limitations](#limitations)).

## Allocation design

The regime maps to a fixed multiplier on a weekly baseline contribution: Calm 1.0x, Normal 1.5x, Stress 2.0x and Crisis 2.5x. These are a policy choice fixed by design. I did not tune them against returns, and I make no claim here that they improve returns. NB08 section 13 simulates regime-aware against passive dollar-cost averaging, but it uses full-sample parameters and thresholds, so I treat it as an in-sample illustration that a later backtest will replace. That backtest, of multiplier schedules without look-ahead, is drafted and parked until the core project is finished.

## Design principles

- **One source for every statistic.** Notebooks write statistics to `data/locked_metrics.json` and read them back by key, and prose renders from those values, so the text updates with every rerun.
- **Data checked against the exchange.** NB01 compares every session with the NYSE calendar from `pandas_market_calendars`, drops an incomplete final session and removes a zero-volume session on 2023-05-24.
- **Benchmarks before models.** Every model faces a naive baseline on the same test window, and null results are reported as findings.
- **Uncertainty measured directly.** Diebold-Mariano tests with Newey-West variance, block-bootstrap intervals, three seeds for the networks and a 1% materiality threshold for ties.
- **A system that audits itself.** Calibration checks, a VaR backtest and monitoring bands decide whether the production model stays in service.

## Repository structure

```text
sp500-market-intelligence-system/
├── notebooks/
│   ├── 01_data_preparation_eda.ipynb
│   ├── 02_statistical_diagnostics.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_Baseline_Forecasting_Models.ipynb
│   ├── 05_volatility_forecasting.ipynb
│   ├── 06_deep_learning_comparison.ipynb
│   ├── 07_anomaly_detection.ipynb
│   └── 08_risk_intelligence_output.ipynb
├── docs/                         Markdown export of each notebook, with outputs
├── data/
│   ├── locked_metrics.json       every cited statistic, one block per notebook
│   ├── sp500_cleaned.parquet     validated prices and log returns, also as .csv
│   ├── sp500_eda_enriched.parquet  EDA columns from NB01, also as .csv
│   ├── sp500_features.parquet    modelling frame from NB03
│   ├── nb05_predictions.parquet  GARCH walk-forward forecasts
│   ├── nb06_predictions.parquet
│   ├── nb07_anomalies.parquet
│   └── nb08_risk_report.parquet
├── reports/
│   ├── figures/                  static charts exported by NB01 and NB02
│   └── risk_report.json          the Daily Market Risk Report as data
├── environment.yml
└── README.md
```

## Reproducing the results

```bash
git clone https://github.com/Mena-Beshara/sp500-market-intelligence-system.git
cd sp500-market-intelligence-system
conda env create -f environment.yml
conda activate sp500-intel
```

Run the notebooks in order from 01 to 08, restarting the kernel before each. Only NB01 downloads data, and it fixes the as-of date at the last complete NYSE session, so a fresh run uses newer data and every figure in `data/locked_metrics.json` will move. This README reports runs on data as of 2026-09-25. NB06 is the slow step: its three-seed walk-forward took **2,129** seconds on CPU in the run reported here. Its results reproduce exactly when it is rerun on the same machine and library versions, and can differ on other hardware or versions. NB06, NB07 and NB08 read parameters that NB05 exports, so rerun every notebook after the one you change. To execute a notebook without opening it:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/06_deep_learning_comparison.ipynb
```

## Technology

| Area | Tools |
|---|---|
| Data | yfinance, pandas, NumPy, pyarrow (Parquet), pandas_market_calendars |
| Statistics and forecasting | SciPy, statsmodels, arch, Prophet |
| Machine learning | scikit-learn, TensorFlow 2.21.0 (CPU) |
| Visualisation | Plotly, with kaleido for static export |
| Environment | Python 3.11, Conda, Jupyter |

## Corrections

- **15 Dec 2026, persistence.** After a review of the code, NB05 and NB08 now weight γ by the squared size of negative surprises, E[Z²; Z < 0] = **0.5496**, instead of by how often they happen, P(Z < 0) = **0.4730**. Persistence moves from **0.9789** to **0.9949**. Under a symmetric distribution both weights are one half, which is why the shortcut only went wrong after the move to the skewed t. Forecasts, the walk-forward results and the VaR were not affected: arch runs the fitted model itself, and persistence only summarises it. NB06's export still quotes the old 0.9789 and a 33-day half-life until NB06 is next rerun.
- **15 Dec 2026, the mean.** NB08's calibration check and next-day expected move now include the model's mean return. The bias moves from **-0.6%** to **-0.8%**, the slope stays **1.000**, and the latest expected move from **0.4871%** to **0.4892%**. NB05's headline still leaves the mean out; its side check puts the lead over persistence at 30.7% rather than 30.8%.

## Limitations

- The system covers one asset at daily frequency. Other assets and portfolio construction are out of scope.
- Walk-forward results come from a single 252-day test window, which is one draw from one market regime.
- Regime thresholds, the VaR backtest, the calibration checks and the anomaly flags use full-sample parameters. They validate the model's specification, not a live deployment record.
- The absolute daily return is a noisy proxy for latent volatility, and every forecast score inherits that noise.
- Forecasts come from history and cannot anticipate events without precedent in the sample.

## Roadmap

- Present the allocation multipliers in NB08 as a fixed policy choice, and relabel or remove the in-sample comparison in section 13.
- Move reusable logic into a `src/` package (data ingestion and validation, feature engineering, GARCH fitting, regime classification and signal generation) with unit tests in `tests/`.
- After the core project: the multiplier-schedule backtest in its own notebook, outside the 01 to 08 pipeline, with GARCH parameters and regime cut-offs estimated only from data available at each date.

## Disclaimer

This repository is a portfolio project for education and research. Nothing in it constitutes financial or investment advice. The system provides quantitative decision-support information only, and every investment decision remains the investor's responsibility.

Built by Mena Beshara. [LinkedIn](https://www.linkedin.com/in/mena-beshara) · [GitHub](https://github.com/Mena-Beshara)