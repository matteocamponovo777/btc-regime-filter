<div class="cover">

# Calm or Storm? An Unsupervised Regime Filter for Bitcoin Drawdown Control

**[FULL NAME]**

Capstone Project, **Type A: Free Application (Industry Focus)**

AI for Finance, MiF AG-1 · Prof. Josep Gisbert · 9 December 2026

Word count (main text, excluding abstract, figures, tables and annexes): **[WORDS]**

Code and data: **[REPO_URL]**

</div>

## Abstract

Bitcoin is now held by pension funds, wealth managers and corporate treasuries through spot exchange-traded funds, yet it has lost more than 75% from its peak twice in the last decade. This paper asks whether an unsupervised machine-learning model can reduce that drawdown risk without sacrificing risk-adjusted return. A Gaussian mixture model clusters each day into market regimes using four backward-looking features (realised volatility, momentum, distance from the six-month high and a volatility ratio). A long-only allocation moves to cash in the regime that resembles a bear market. Nine models are refit monthly on an expanding window using only past data. The specification was fixed on 2017-2019 and evaluated out of sample from January 2020 to November 2026 on daily BTC-USD prices, net of 10 basis points of trading costs. The regime filter cut the maximum drawdown from -77% (buy-and-hold) to -51%, below a 200-day moving-average rule (-64%) and volatility targeting (-72%), while its Sharpe ratio (0.79) was statistically indistinguishable from buy-and-hold (0.84). The drawdown was smaller in 93% of block-bootstrap resamples. A supervised XGBoost classifier performed worst (Sharpe 0.62). A trailing stop-loss beat the filter's drawdown for only 3 of 15 threshold settings. Applied unchanged to Ether, Litecoin, XRP and Dogecoin, the filter lowered the maximum drawdown on every coin by 10 to 16 percentage points. The model is a risk-control tool, not a source of excess return: it gives up about ten points of annual return in exchange for a much shallower worst case.

## 1. Introduction and Business Problem

Since the US Securities and Exchange Commission approved spot bitcoin exchange-traded products in January 2024, bitcoin has moved from retail speculation into institutional portfolios. Wealth managers, pension funds and listed companies now hold it. For these holders the defining risk of bitcoin is not its daily volatility but its drawdowns. Between December 2017 and December 2018 bitcoin lost 83% of its value, and between November 2021 and November 2022 it lost 77%. In our sample even the most recent cycle, from October 2025, produced a 53% decline. A loss of that size forces institutions to cut positions under risk limits and triggers client redemptions. Recovering from a 77% loss requires a 335% gain.

**The financial objective** of this project is therefore precise: *reduce the maximum drawdown of a long-only bitcoin allocation, without reducing its Sharpe ratio, after transaction costs and using only information available at the time of each decision.* Success is defined before looking at the results by three metrics: (i) maximum drawdown lower than buy-and-hold and lower than standard risk-control rules; (ii) Sharpe ratio not significantly below buy-and-hold; (iii) the result holds out of sample, under higher costs and on other crypto-assets. Put simply, the model is not designed to make more money than holding bitcoin; it is designed to lose less when bitcoin crashes. A filter that sits in cash part of the time will usually earn less than buy-and-hold in an asset that rose more than a hundredfold.

**Why a regime model?** The economic premise is that crypto markets alternate between persistent states, such as steady bull markets, choppy sideways markets and turbulent bear markets, and that the states are visible in recent price behaviour. Regime-switching models have a long history in finance (Hamilton, 1989; Ang and Timmermann, 2012). Moreira and Muir (2017) show that scaling exposure down when volatility is high improves risk-adjusted returns across equity factors. Liu and Tsyvinski (2021) document strong time-series momentum in cryptocurrencies, which suggests that trends, not just volatility, define crypto regimes.

**Why machine learning rather than a simple rule?** The common simple alternatives each use one signal. A 200-day moving-average rule (Faber, 2007) uses trend, volatility targeting uses volatility, and a trailing stop-loss uses only the fall from the last peak. None of them can tell a *volatile bull market*, which an investor wants to own, from a *volatile crash*, which an investor wants to avoid. An unsupervised Gaussian mixture model (GMM, Lecture 4) learns the joint distribution of several state variables and discovers these combinations without being told what a bear market is. This matters because there is no reliable label: supervised learning (Lecture 3) would need "a bad period" defined in advance, and short-horizon return labels are very noisy. We test that argument directly by including a supervised XGBoost classifier among the benchmarks.

## 2. Data and Methodology

### 2.1 Data

The main dataset is the daily BTC-USD open, high, low, close and volume series from Yahoo Finance distributed with the course's Session 8 lab: 4,443 consecutive daily observations from 17 September 2014 to 15 November 2026. The file has no missing values, duplicated dates or gaps, and the code asserts this on load. For robustness we use the free Coin Metrics Community Data (daily USD reference prices) for bitcoin, Ether, Litecoin, XRP and Dogecoin up to 23 May 2026, the last date in those files. Its bitcoin series matches Yahoo to a median absolute difference of 0.16%, with a 0.99 correlation of daily log returns, which makes it a useful second-vendor check.

Prices are non-stationary, so all model inputs are returns, ratios or volatilities.

### 2.2 Features

Four features describe the state of the market at the close of day *t*, each computed only from data up to *t*:

| Feature | Definition | What it captures |
|---|---|---|
| `vol_30` | 30-day standard deviation of daily log returns, annualised (×√365) | Risk level |
| `mom_30` | Sum of log returns over the last 30 days | Short-term trend |
| `dd_180` | Close divided by the highest close of the last 180 days, minus 1 | Depth of the current drawdown |
| `vol_ratio` | 7-day volatility divided by 30-day volatility | Whether risk is rising or falling |

*Table 1. Regime-model features. All are backward-looking and use closing prices only, which lets the same model run on any asset.*

The features are standardised at each refit using the mean and standard deviation of the training window only, so test-period information never leaks into the scaling.

### 2.3 Model: walk-forward Gaussian mixture regimes

At each refit date *T* (every 30 days, starting 1 January 2017), we:

1. take all feature rows dated up to *T* (an expanding window, at least 21 months long);
2. fit a Gaussian mixture with *K* components and full covariance matrices (10 random initialisations, best likelihood kept);
3. assign each training day to its most likely regime and label as **bear** the regime with the deepest average drawdown (`dd_180`), so the labelling uses only training data;
4. for every day *t* until the next refit, compute the posterior regime probabilities *P(k | x_t)* and set the bitcoin exposure to *w_t = 1 − P(bear | x_t)*.

Probabilities rather than hard labels give a smooth exposure, which reduces trading. Because mixture-model regimes depend on the number of components and the random initialisation, the final strategy is a **committee**: the average exposure of nine models, *K* ∈ {2, 3, 4} × seeds {0, 1, 2}.

### 2.4 Backtest design and look-ahead control

The exposure *w_t* computed at the close of day *t* is held during day *t+1*. The strategy's return is *w_t* times bitcoin's simple return on *t+1*, minus a cost of 10 basis points times the absolute change in exposure. This is a typical exchange taker fee; we test 0 to 50 bp. Cash earns zero, which is conservative given 4-5% Treasury bill yields in 2023-2025. There is no leverage and no shorting. Metrics are annualised with 365 days.

Four safeguards address leakage and look-ahead bias:

* **Time-ordered refitting.** Every model is fitted on data up to *T* and used only for positions held after *T*. There is no shuffling and no k-fold mixing of past and future.
* **Embargo for the supervised benchmark.** The XGBoost label for day *t* depends on returns from *t+1* to *t+14*, so at each refit the last 14 training rows are dropped because their labels are not yet known (López de Prado, 2018).
* **Automated look-ahead test.** `tests/test_no_lookahead.py` randomly changes every price after a cut-off date and checks that no feature or position before that date changes, for every model and benchmark. It also checks that a position taken at the close of day *t* earns the return of day *t+1*. All checks pass.
* **Development/test split.** All design choices were made on **2017-2019 (development)** with data truncated at 31 December 2019: the feature set, the rule that maps regimes to positions and the *K* grid. **2020 to November 2026 (test)** is reported as the out-of-sample result. Annex A shows the full development grid. The chosen specification had the highest average development Sharpe across *K*. For transparency: during early exploration some test-period numbers were printed for earlier variants and for individual *K* values before the committee was fixed. The committee was chosen to avoid picking a single *K*, and every individual model's test result is reported in Annex B.

### 2.5 Benchmarks

| Benchmark | Rule | Why it is included |
|---|---|---|
| Buy and hold | Exposure 1 | What the investor does by default |
| 200-day moving average | Exposure 1 if price > 200-day average, else 0 | Industry-standard trend filter |
| Volatility targeting | Exposure = min(1, 50% / `vol_30`) | Moreira-Muir style risk scaling |
| Volatility threshold | Cash when `vol_30` is above its own past 80th percentile | Simple rule version of "high-risk regime" |
| XGBoost classifier | Hold if P(next 14-day return > 0) > 0.5; 10 features, walk-forward, embargo | Supervised machine-learning alternative (Chen and Guestrin, 2016) |
| Trailing stop-loss | Sell after a 10% fall from the peak, buy back after a 30% rebound from the low (thresholds chosen on 2017-2019 from a 15-setting grid) | The most common practitioner risk control |

*Table 2. Benchmarks. All are run through the same backtest engine, with the same costs and timing.*

XGBoost uses deliberately conservative settings for noisy data (depth 3, 200 trees, learning rate 0.05, subsampling 0.8, minimum child weight 20, L2 penalty 5).

### 2.6 Evaluation

Beyond Sharpe ratio, maximum drawdown and compound annual growth rate (CAGR), we report the Calmar ratio (CAGR / |max drawdown|), the Sortino ratio, average exposure, annual turnover and cost drag. Statistical significance is assessed with a **circular block bootstrap** (Politis and Romano, 1992) using 20-day blocks and 2,000 resamples. Blocks preserve volatility clustering. Sharpe ratios use a zero risk-free rate, consistent with cash earning zero in the backtest.

## 3. Empirical Results

### 3.1 Out-of-sample performance

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max DD | Calmar | Exposure | Turnover/yr |
|---|---|---|---|---|---|---|---|---|
| **Regime filter (GMM)** | 27.2% | 41.0% | 0.79 | 1.02 | -50.6% | 0.54 | 0.67 | 11.4 |
| Buy and hold | 37.8% | 59.2% | 0.84 | 1.14 | -76.6% | 0.49 | 1.00 | 0.0 |
| 200-day MA | 31.5% | 42.2% | 0.86 | 0.97 | -64.3% | 0.49 | 0.59 | 8.4 |
| Volatility targeting 50% | 27.7% | 48.7% | 0.75 | 0.99 | -72.0% | 0.39 | 0.88 | 3.7 |
| Volatility threshold rule | 24.3% | 54.2% | 0.68 | 0.85 | -73.8% | 0.33 | 0.93 | 3.8 |
| XGBoost classifier | 19.2% | 47.2% | 0.62 | 0.64 | -66.2% | 0.29 | 0.60 | 52.9 |
| Trailing stop-loss (10% / 30%) | 21.1% | 28.0% | 0.82 | 0.68 | -27.1% | 0.78 | 0.28 | 5.5 |

*Table 3. Test period, 1 January 2020 to 15 November 2026, net of 10 bp costs. Max DD = maximum drawdown.*

The regime filter meets objectives (ii) and (iii) and most of (i). Its maximum drawdown of -51% is 26 percentage points shallower than buy-and-hold and at least 14 points shallower than the moving-average rule, the volatility rules and XGBoost. The one benchmark with a smaller drawdown is the best-tuned trailing stop-loss, discussed in Section 3.4. Its Sharpe ratio of 0.79 is slightly below buy-and-hold (0.84), the moving-average rule (0.86) and the stop-loss (0.82). In money terms, on a $10 million allocation the worst peak-to-trough loss would have been about $5.1 million instead of $7.7 million, a difference of $2.6 million at the point where risk limits and client redemptions bite. The cost is total return: 27% a year instead of 38%. That is the expected price of being in cash a third of the time in a market that rose almost tenfold over the period.

![Growth of $1 and drawdowns in the test period. The regime filter's deepest loss (-51%) compares with -77% for buy-and-hold and -64% for the 200-day moving average.](../results/figures/fig1_equity_drawdown_test.png){width=92%}

**Statistical significance.** The Sharpe difference against buy-and-hold is -0.05, with a 95% bootstrap interval of [-0.44, +0.33]. Against the moving average it is -0.07 [-0.48, +0.35]. The regime filter therefore cannot be distinguished from either on Sharpe, which is consistent with objective (ii). For drawdown, the filter's maximum drawdown is smaller than buy-and-hold's in **93% of resamples**, with an average improvement of 26 points. Seven years of data cannot separate Sharpe ratios less than about 0.4 apart, so the drawdown evidence is much stronger than any return evidence.

### 3.2 Where the protection comes from

![BTC price with periods where the committee holds less than 50% bitcoin (shaded), and the daily exposure.](../results/figures/fig2_price_exposure.png){width=92%}

The model was mostly out of the market during the 2018 bear market, the second half of 2021, most of 2022 and the decline that began in late 2025, and fully invested through the 2020-2021 and 2023-2024 rallies. Table 4 shows the five deepest buy-and-hold drawdowns since 2017.

| Episode (peak → trough) | Regime filter | Buy and hold | 200-day MA |
|---|---|---|---|
| Sep 2017 (Chinese exchange ban) | -29.6% | -35.5% | -35.5% |
| Dec 2017 → Dec 2018 (post-ICO bust) | -52.2% | -83.4% | -70.1% |
| Apr → Jul 2021 (mining ban, leverage flush) | -39.4% | -53.1% | -46.9% |
| Nov 2021 → Nov 2022 (Terra, Celsius, FTX) | -40.9% | -76.6% | -36.8% |
| Oct 2025 → Jun 2026 | -34.1% | -53.1% | -19.6% |

*Table 4. Strategy return from each buy-and-hold peak to its trough, net of costs. The first two episodes are in the development period.*

The filter lost less than buy-and-hold in all five crashes. The moving-average rule did better in the two slow declines (2022 and 2025-2026), because it exits once and stays out; the regime filter did better in faster crashes and in 2018. The two are complementary.

**What the regimes mean.** Profiling the three-regime model (Annex B) makes the output interpretable in financial terms. Regime 1, the "bull", has a +13% 30-day trend, is 9% below the six-month high and has 54% volatility; the committee holds 89% bitcoin there. Regime 0, "sideways", is calm (51% volatility) but 23% below its high; exposure is 63%. Regime 2, the "storm", combines 81% volatility, a -7% trend and a 37% drawdown; exposure falls to 30%. Without labels, the model found the distinction a portfolio manager would draw by eye.

### 3.3 Why not supervised learning?

The XGBoost classifier was the weakest strategy (Sharpe 0.62). Predicting the sign of the next 14-day return is close to a coin flip, so its signal flips often, producing turnover of 53 times a year and a cost drag of 5.3% a year. At 50 bp costs its return turns negative (Annex C). The unsupervised model avoids this by describing the *current* state, a far easier task that gives a stable signal. This is the central methodological finding: for risk control in crypto, learning the structure of the present beats forecasting the future.

### 3.4 Robustness

![Reward (Sharpe) against worst loss (maximum drawdown), test period. Upper-left is better.](../results/figures/fig3_risk_return_test.png){width=70%}

**Transaction costs.** At 0, 10, 25 and 50 bp the regime filter's test Sharpe is 0.82, 0.79, 0.75 and 0.68, and its maximum drawdown stays between -49% and -56%. Turnover of about 11 times a year costs 1.1% a year at 10 bp, cheap enough even at retail fees.

**Model choices.** Individual models are noisier than the committee (Annex B). Out-of-sample Sharpe ranges from 0.62 to 0.88 and maximum drawdown from -45% to -65%, but every one of the nine has a smaller drawdown than buy-and-hold. Refitting quarterly instead of monthly gives a Sharpe of 0.88 and a drawdown of -50%, so the result does not depend on refit frequency.

**Sub-periods.** The filter beat buy-and-hold in the down years 2018 (-30% vs -74%), 2022 (-18% vs -64%) and 2026 to date (-15% vs -25%), and lagged in strong up years such as 2020, 2021 and 2023, as a risk-control overlay should (Annex C). It was slightly worse than buy-and-hold in 2025 (-9% vs -6%).

**Comparison with a stop-loss.** A trailing stop-loss is the simplest practitioner risk control, so we tested 15 settings (sell after a 10-30% fall from the peak, buy back after a 10-30% rebound) and kept the best on 2017-2019. Out of sample, that setting (10% / 30%) had a smaller drawdown than the regime filter (-27% vs -51%) and a similar Sharpe ratio (0.82 vs 0.79). Three observations explain why we still prefer the regime filter for the stated objective:

* **Fragility.** Across the 15 settings the test-period maximum drawdown ranges from -27% to -74%, and the neighbouring setting (10% stop, 10% re-entry) lost -70% (Annex D). The median setting had a -60% drawdown and a 0.78 Sharpe ratio, worse than the regime filter on both; the regime filter had a smaller drawdown than 12 of the 15 settings. Even against the best setting, the Sharpe difference (-0.03, 95% bootstrap interval [-0.66, +0.65]) is not distinguishable from zero. The nine regime models, in contrast, all fall between -45% and -65%. A stop-loss works only if two arbitrary thresholds happen to be right.
* **It is barely a bitcoin allocation.** The best stop-loss held bitcoin only 28% of the time and earned 21% a year, against 67% exposure and 27% a year for the regime filter. A fund mandated to hold bitcoin cannot sit in cash three-quarters of the time.
* **Fixed thresholds versus learning.** Bitcoin's realised volatility fell from about 80% a year in 2017-2021 to about 45% in 2023-2026, so a fixed "10% fall" means something very different in the two markets. Stop-loss thresholds stay fixed unless someone re-tunes them, whereas the regime model re-estimates its regimes every month and so re-learns what "turbulent" means as the market matures. This sample cannot prove that more data will keep improving it; it is a reason to prefer an adaptive model, not a guarantee.

**Other assets and a second data vendor.** The model was run, without any change, on Coin Metrics data (test period January 2020 to May 2026):

| Asset | Sharpe filter | Sharpe B&H | Max DD filter | Max DD B&H |
|---|---|---|---|---|
| Bitcoin (Coin Metrics) | 0.86 | 0.92 | -58.5% | -76.7% |
| Ether | 0.97 | 0.95 | -69.2% | -79.4% |
| Litecoin | 0.35 | 0.49 | -72.5% | -88.9% |
| XRP | 0.69 | 0.79 | -70.2% | -83.2% |
| Dogecoin | 0.94 | 0.91 | -78.1% | -92.3% |

*Table 5. Out-of-sample transfer to other coins, 10 bp costs.*

The drawdown reduction holds on every asset, by 10 to 18 points, while the Sharpe ratio is higher on two coins and lower on three. Two caveats follow. First, the bitcoin result is sensitive to the data vendor (-58% on Coin Metrics prices against -51% on Yahoo), because small price differences shift regime boundaries: the direction is stable, the exact size is not. Second, on the alt-coins volatility targeting is competitive and sometimes better, so the advantage over simple rules is clearest on bitcoin.

## 4. Conclusion and Implementation Risks

An unsupervised Gaussian-mixture regime filter, refit monthly on past data only, reduced bitcoin's out-of-sample maximum drawdown from -77% to -51% after costs. It kept a Sharpe ratio statistically indistinguishable from buy-and-hold and beat the moving-average, volatility-based and supervised benchmarks on drawdown. A well-tuned trailing stop-loss reached a smaller drawdown, but only for a few of its settings and while holding bitcoin just 28% of the time; the regime filter's protection was far more stable, and, unlike fixed thresholds, it re-learns its regimes as the market changes. The same model, unchanged, reduced drawdowns on four other crypto-assets. A supervised XGBoost alternative failed, which supports the choice of unsupervised regime detection for this problem. Buy-and-hold still produced the highest total return, so the model is not a money-making strategy. Its value is risk control: it suits an allocator who must stay within a loss limit, such as a wealth manager offering a bitcoin sleeve or a corporate treasury, more than one seeking maximum return.

**Implementation risks.**

* **Overfitting and selection.** Twenty-four specifications were compared on a three-year development window that contains only one full boom-bust cycle. The committee and the reporting of every individual model reduce, but do not remove, this risk. A deflated Sharpe ratio (Bailey and López de Prado, 2014) would penalise the search further. No claim of Sharpe superiority is made.
* **Data limitations.** Twelve years of data contain only three or four complete crypto cycles. Daily closes ignore intraday crashes, and Yahoo's composite price differs from any single exchange. The vendor sensitivity in Table 5 shows that regime boundaries move with small data differences.
* **Regime instability.** The model only recognises states that resemble the past. A new type of crisis, such as an exchange failure, is detected only once volatility and drawdown have risen: the filter reacts within days but cannot anticipate.
* **Execution and costs.** The backtest trades at the daily close with a flat 10 bp cost. Real execution during crashes faces wider spreads, slippage and possible exchange outages. A fund using spot ETFs could trade only on exchange days and would face tax events on each exit.
* **Computational cost** is negligible (about three minutes on a laptop).
* **Regulation and governance.** In the EU, crypto-asset services are regulated under MiCA, fully applicable since December 2024, and many regulated funds can hold bitcoin only through exchange-traded products. A bank or asset manager would treat the filter as a model subject to model-risk management (validation, monitoring and documentation, as in the Federal Reserve's SR 11-7 guidance). The model's interpretability is an advantage here: each regime has a clear financial meaning and every exposure can be explained.

Natural extensions are combining the regime filter with the moving-average rule, which protected better in slow declines, adding a cash yield, and testing hidden Markov models that use regime persistence explicitly.

## Use of Generative AI

Claude (Anthropic, Claude Opus model, accessed through Claude Code) was used as a coding and writing assistant: to draft and debug the Python code, to suggest robustness checks and to help edit the text. All numerical results were produced by the code in the linked repository and checked by the author, who is responsible for the content, methodology and interpretation.

## References

Ang, A., & Timmermann, A. (2012). Regime changes and financial markets. *Annual Review of Financial Economics*, 4, 313-337.

Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94-107.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference*, 785-794.

Coin Metrics (2026). *Coin Metrics Community Network Data*. https://github.com/coinmetrics/data (CC BY-NC 4.0).

Faber, M. T. (2007). A quantitative approach to tactical asset allocation. *Journal of Wealth Management*, 9(4), 69-79.

Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357-384.

Liu, Y., & Tsyvinski, A. (2021). Risks and returns of cryptocurrency. *Review of Financial Studies*, 34(6), 2689-2727.

López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.

Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611-1644.

Politis, D. N., & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In R. LePage & L. Billard (Eds.), *Exploring the Limits of Bootstrap* (pp. 263-270). Wiley.

<div class="annex">

## Annex A. Development-period model selection (2017-2019 only)

ANNEX_A

*Mean development Sharpe across K = 2, 3, 4 for each feature set and regime-to-position rule (data truncated at 31 Dec 2019). Rule "bear": cash in the deepest-drawdown regime. Rule "sharpe": hold regimes whose past same-day returns were positive. Selected: feature set B with the "bear" rule. Full grid: `results/tables/dev_selection_grid.csv`.*

## Annex B. Regime profile and model sensitivity

ANNEX_B1

*Average feature values per regime for the K = 3, seed 0 model, test and development days (regimes ranked by volatility), with the committee's average exposure.*

ANNEX_B2

*Each committee member alone, net of 10 bp costs.*

## Annex C. Calendar-year returns and transaction-cost sensitivity

ANNEX_C1

ANNEX_C2

*Test period. Costs in basis points per unit of exposure traded.*

## Annex D. Trailing stop-loss: every setting

ANNEX_D

*Development (2017-2019) and test (2020-2026) results for each stop / re-entry pair, net of 10 bp costs. The setting with the best development Sharpe (10% / 30%) is the one reported in Table 3.*

</div>
