Python 3.14.7 (tags/v3.14.7:823f032, Aug  5 2026, 10:51:32) [MSC v.1944 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.
# # Predicting Next-Day S&P 500 Direction
#
# ## ECON 3015A Final Program and Analysis
#
# This project tests whether a random-forest classifier can use historical S&P 500 market data to predict whether the index closes higher on the next trading day. It builds on the course baseline and uses a chronological backtest so that each prediction uses only information available before that date.
#
# ------------------------------------------------------------
#
# ## 1. Research Question and Background
#
# **Research question:** Can daily S&P 500 price and volume information help predict whether the index will close higher on the next trading day?
#
# The importance of this issue is that both investors, companies, and governments depend on market expectations to make their decisions. The prediction model can be considered successful due to using future information by mistake; therefore, in this research, the model will be tested for further dates.
#
# The data are historical daily prices of the S&P 500 provided by the instructor from Yahoo Finance. The key assumptions are that historical data in the market could include very few predictive patterns and that historical data are still relevant in testing a model that is built for predicting future events. The original project citation was a publicly available prediction of S&P 500 through the use of a random forest. The class version of the starting project used the same idea in ECON 3015A. My contributions to the project are listed below.
#
# ------------------------------------------------------------
#
# ## 2. Load Data and Packages
#
# ------------------------------------------------------------
#
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, accuracy_score

DATA_FILE = Path('sp500.csv')
if not DATA_FILE.exists():
    raise FileNotFoundError('Place sp500.csv in the same folder as this notebook.')

sp500 = pd.read_csv(DATA_FILE, index_col=0)
sp500.index = pd.to_datetime(sp500.index, utc=True).tz_localize(None)
sp500 = sp500.sort_index().loc['1990-01-01':].copy()
required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
sp500 = sp500.dropna(subset=required_columns)
print(f'Observations: {len(sp500):,}')
print(f'Date range: {sp500.index.min().date()} to {sp500.index.max().date()}')
sp500.head()

# ------------------------------------------------------------

# ## 3. Define the Outcome and Backtesting Method
#
# `Target` equals 1 when the next trading day's closing price is higher than the current closing price, and 0 otherwise. The last row is removed because there is no next-day close. The backtest uses an expanding training window: for each test block, the model trains on all earlier rows and predicts the next block. This avoids look-ahead bias.
#
# ------------------------------------------------------------
#
sp500['Tomorrow'] = sp500['Close'].shift(-1)
sp500 = sp500.dropna(subset=['Tomorrow']).copy()
sp500['Target'] = (sp500['Tomorrow'] > sp500['Close']).astype(int)
sp500[['Close', 'Tomorrow', 'Target']].tail()

# ------------------------------------------------------------

def make_model(n_estimators=30, min_samples_split=100):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_split=min_samples_split,
        random_state=1,
        n_jobs=-1
    )

def backtest(data, predictors, model, start=6000, step=750, probability_threshold=None):
    all_predictions = []
    for i in range(start, len(data), step):
        train = data.iloc[:i]
        test = data.iloc[i:i + step]
        model.fit(train[predictors], train['Target'])
        if probability_threshold is None:
            predicted = model.predict(test[predictors])
        else:
            probabilities = model.predict_proba(test[predictors])[:, 1]
            predicted = (probabilities >= probability_threshold).astype(int)
        all_predictions.append(pd.DataFrame({'Target': test['Target'], 'Predictions': predicted}, index=test.index))
    return pd.concat(all_predictions)

def summarize_results(predictions, label):
    return {
        'Model': label,
        'Precision': precision_score(predictions['Target'], predictions['Predictions'], zero_division=0),
        'Accuracy': accuracy_score(predictions['Target'], predictions['Predictions']),
        'Predicted Up Days': int(predictions['Predictions'].sum()),
        'Test Days': len(predictions)
    }

# ------------------------------------------------------------

# ## 4. Baseline Analysis
#
# The classroom baseline uses the daily close, volume, open, high, and low as predictors. It uses 30 trees and requires 100 observations before a tree can split. This section retains the Milestones 3 and 4 baseline for comparison.
#
# ------------------------------------------------------------
#
baseline_predictors = ['Close', 'Volume', 'Open', 'High', 'Low']
baseline_predictions = backtest(
    sp500, baseline_predictors, make_model(n_estimators=30, min_samples_split=100)
)
baseline_summary = summarize_results(baseline_predictions, 'Original baseline')
pd.DataFrame([baseline_summary])

# ------------------------------------------------------------

# ## 5. Extension: Moving-Average Ratios, Recent Trend, and a Probability Rule
#
# The data in my extension indicates the location of the market in relation to its mean closing price from the past period and the number of previous up days over certain look-back periods. The look-back periods are five, 20, 60, and 250 days. It also makes use of a large random forest of 200 trees, and a day is considered to be up when the probability of the rise is more than 0.58.
#
# The probability threshold is a decision rule: it makes the model more selective about predicting an up day. I compare the extension with a baseline re-run on the same shorter period after the 250-day feature window has removed its initial missing observations.
#
# ------------------------------------------------------------
#
extended_data = sp500.copy()
horizons = [5, 20, 60, 250]
extension_predictors = []

for horizon in horizons:
    average_close = extended_data['Close'].rolling(horizon).mean()
    ratio_column = f'Close_Ratio_{horizon}'
    trend_column = f'Trend_{horizon}'
    extended_data[ratio_column] = extended_data['Close'] / average_close
    extended_data[trend_column] = extended_data['Target'].shift(1).rolling(horizon).sum()
    extension_predictors.extend([ratio_column, trend_column])

extended_data = extended_data.dropna(subset=extension_predictors).copy()
print('Extended-data date range:', extended_data.index.min().date(), 'to', extended_data.index.max().date())
extended_data[extension_predictors].head()

# ------------------------------------------------------------

matched_baseline_predictions = backtest(
    extended_data, baseline_predictors, make_model(n_estimators=30, min_samples_split=100)
)
extension_predictions = backtest(
    extended_data,
    extension_predictors,
    make_model(n_estimators=200, min_samples_split=50),
    probability_threshold=0.58
)

matched_baseline_summary = summarize_results(matched_baseline_predictions, 'Baseline on matched period')
extension_summary = summarize_results(extension_predictions, 'Extended model')
results_table = pd.DataFrame([baseline_summary, matched_baseline_summary, extension_summary])
results_table.assign(Precision=results_table['Precision'].round(3), Accuracy=results_table['Accuracy'].round(3))

# ------------------------------------------------------------

# ## 6. Results Figure
#
# Precision is the percentage of predicted up days that actually went up. The matched-period comparison is the fairest comparison because both models use the same test dates.
#
# ------------------------------------------------------------
#
plot_data = results_table.iloc[1:].copy()
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(plot_data['Model'], plot_data['Precision'], color=['#4C78A8', '#59A14F'])
ax.set_ylim(0, 0.65)
ax.set_ylabel('Precision')
ax.set_title('Precision on the Same 2014–2026 Test Period')
for bar, value in zip(bars, plot_data['Precision']):
...     ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f'{value:.3f}', ha='center')
... plt.tight_layout()
... plt.show()
... 
... # ------------------------------------------------------------
... 
... # ## 7. Validation
... #
... # Both the construction of the Target and the temporal order of the backtest were investigated. As of October 18, 2013, the close is 1744.50, while the next close is 1744.66; therefore, Target must be 1. As of October 22, 2013, the close is 1754.67, while the next close is 1746.38; therefore, Target must be 0.
... #
... # This validation establishes that the target calculation matches the stated rule and that test observations occur after training observations. It does not establish that the model will work in the future, that the predictors cause market movements, or that the strategy would earn a profit.
... #
... # ------------------------------------------------------------
... #
... validation_check = sp500.loc['2013-10-18':'2013-10-24', ['Close', 'Tomorrow', 'Target']]
... print(validation_check)
... print('Baseline test period:', baseline_predictions.index.min().date(), 'to', baseline_predictions.index.max().date())
... print('Extension test period:', extension_predictions.index.min().date(), 'to', extension_predictions.index.max().date())
... 
... # ------------------------------------------------------------
... 
... # ## 8. Conclusions and Limitations
... #
... # On the matched 2014–2026 test period, the extended model's precision is expected to be higher than the baseline's, but it makes fewer up predictions because of the 0.58 probability threshold. This suggests that moving-average ratios, recent trends, and a more selective decision rule can improve the reliability of an up prediction in this historical sample.
... #
... # This is not conclusive proof that there is an investment strategy that can make profits. Accuracy doesn’t take into account the size of gains, errors from bad forecasts, transaction costs, taxes, and risks. The model doesn’t take into consideration any macroeconomic news, interest rate changes, earnings announcements, or any surprises either. The next stage would be to run a simulation for a simple investment strategy using transaction costs and compare it against buy-and-hold.
#
# ------------------------------------------------------------
#
# ## Documentation Log
#
# | Code element or concept | Source | What I learned |
# |---|---|---|
# | `shift(-1)` | [pandas documentation](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.shift.html) | It moves the next row's value into the current row. I used it to put tomorrow's close beside today's close. |
# | `RandomForestClassifier` | [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) | It combines decision trees. `min_samples_split` limits how easily the trees can create smaller branches. |
# | `predict_proba()` | [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier.predict_proba) | It returns estimated probabilities for each class, which made it possible to use the 0.58 up-day decision threshold. |
# | `precision_score()` | [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html) | It measures the share of positive predictions that were actually positive. It is not the same as accuracy or investment return. |
#
# ------------------------------------------------------------
#
# ## AI Use Log
#
# I used generative AI to help explain unfamiliar random-forest functions, organize the notebook, and propose a way to evaluate moving-average features without using future data. I checked the final results by running the notebook with the instructor-provided CSV and comparing the code behavior with the linked pandas and scikit-learn documentation.
