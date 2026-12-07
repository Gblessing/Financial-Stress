# Financial-Stress
PREDICTING LIQUIDITY STRESS USING MOBILE MONEY TRANSACTION DATA

# Abstract
This project investigates whether mobile money transaction behaviour can be used to identify customers who are likely to experience liquidity stress within the next 30 days. The task uses six months of mobile money transaction history and frames the problem as a supervised binary classification task. The supplied Python implementation loads separate training and test datasets, creates customer grouping identifiers, engineers transaction and account-balance features, and builds a preprocessing and Logistic Regression pipeline. Numerical variables are transformed using a signed logarithmic transformation and standardised, while categorical variables are one-hot encoded. Model validation uses five-fold GroupKFold cross-validation and out-of-fold predicted probabilities, with ROC-AUC calculated as a validation metric. The implementation also selects a classification threshold by maximising F1-score and produces a test prediction file containing a class prediction and probability. The project description specifies a challenge score based on Log Loss (60%) and ROC-AUC (40%). The supplied code does not include printed metric outputs or the underlying data files, so this report describes the implemented methodology without inventing performance results.

# link to the colab
```
https://colab.research.google.com/drive/10GLDp36qD6YwzJd9FWOVDZ0cWEpYuv83?usp=sharing
```
# Introduction
Mobile money plays an important role in everyday financial activity across Africa. Individuals and small businesses use it to receive income, transfer funds, pay bills, deposit and withdraw money, and manage routine expenses. Changes in these transaction patterns may provide useful signals about a customer's financial condition.

# Project Background
The project is based on the challenge question: “Can you use mobile money transactions to spot early signs of financial hardship?” It aims to use six months of customer transaction history to predict the binary target variable liquidity_stress_next_30d, which indicates whether a customer is likely to experience liquidity stress in the next 30 days.

# Problem Statement
Financial institutions may not identify emerging customer liquidity difficulties early enough when relying only on conventional indicators or manual review. The project addresses this problem by developing a machine learning model that analyses historical mobile money activity and estimates the probability of future liquidity stress.

# Aim and Objectives
The aim is to develop a classification model that predicts the likelihood of customer liquidity stress within the next 30 days using six months of mobile money transaction history.
  1. Load, Inspect, and Explore the training and test datasets.
  2. Clean the dataset i.e identify missing data, imbalance, etc.
  3. Engineer transaction activity, balance, and cash-flow features.
  4. Preprocess numerical and categorical variables for machine learning.
  5. Train a Logistic Regression classification model.
  6. Validate model predictions using five-fold GroupKFold cross-validation.
  7. Assess predictive performance using metrics relevant to the challenge, particularly Log Loss and ROC-AUC.
  8. Generate probability estimates and a prediction output for the test dataset.

# Data
> In Colab the data is read from `/content/drive/MyDrive/Project DSA/`. Adjust the paths if you run it locally.
 
---
 

 
| File | Description |
|---|---|
| `Train.csv` | Labelled customer records, including the target `liquidity_stress_next_30d` |
| `Test.csv` | Unlabelled customer records to score |

**Column groups**
 
- **Profile:** `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`
- **Activity and revenue:** `arpu`, `x_90_d_activity_rate`
- **Monthly transaction totals (months 1 to 6):** `m{i}_{type}_total_value` for `paybill`, `merchantpay`, `mm_send`, `received`, `deposit`, `withdraw`, `transfer_from_bank`
- **Monthly balances (months 1 to 6):** `m{i}_daily_avg_bal`
- **Identifier:** `ID` (dropped before training, kept for the submission file)
 
---
 
## Installation
 
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```
 
**`requirements.txt`**
 
```
pandas
numpy
scikit-learn
matplotlib
seaborn
```
 
Running in Colab also needs `google.colab` (pre-installed there).
 
---
 
## Usage
 
### Google Colab
 
1. Upload `Train.csv` and `Test.csv` to Google Drive under `MyDrive/Project DSA/`.
2. Open the notebook in Colab and run all cells. Drive will be mounted automatically.
3. `predictions.csv` is written to the Colab working directory.
 
 ```import from drive to colab
from google.colab import drive
import pandas as pd
import numpy as np

# Mount Google Drive to the default mountpoint
drive.mount('/content/drive')
```
### ***loading and inspection the data train and test***
```loading and inspection the data train and test
tr = pd.read_csv('/content/drive/MyDrive/Project DSA/Train.csv')
te = pd.read_csv('/content/drive/MyDrive/Project DSA/Test.csv')
print(tr.shape)
print(te.shape)
print(tr["liquidity_stress_next_30d"].value_counts(normalize=True))
print(tr.isna().sum())
```
### ***Customer grouping***
```
key=["arpu", "age", "gender", "region", "smartphone", "segment", "earning_pattern", "x_90_d_activity_rate"]
tr["cust"] = tr.groupby(key).ngroup()
```
### ***separate target, groups,IDs***

```if "liquidity_stress_next_30d" in tr.columns:
    y = tr.pop("liquidity_stress_next_30d")

if "cust" in tr.columns:
    groups = tr.pop("cust")

if "ID" in tr.columns:
    tr = tr.drop(columns="ID")

if "ID" in te.columns:
    ids = te.pop("ID")
```
### ***Feature Engineering***
The `feats(d)` function adds the features described [below](#engineered-features) to both train and test sets.

```features
def feats(d):
  d = d.copy()
  # Corrected to singular 'paybill' to match the dataset's columns
  for s in ["paybill", "merchantpay", "mm_send", "received", "deposit", "withdraw", "transfer_from_bank"]:
    d[f"avg_{s}_value"] = d[[f"m{i}_{s}_total_value" for i in range(1, 7)]].mean(axis=1)
  bal = d[[f"m{i}_daily_avg_bal" for i in range(1, 7)]]
  d["bal_mean"], d["bal_min"], d["bal_std"] = bal.mean(axis=1), bal.min(axis=1), bal.std(axis=1)
  d["bal_trend"] = d["m1_daily_avg_bal"] - d["m6_daily_avg_bal"]
  out = sum(d[f"avg_{s}_value"] for s in ["paybill", "merchantpay", "mm_send", "withdraw"])
  inc = sum(d[f"avg_{s}_value"] for s in ["received", "deposit", "transfer_from_bank"])
  d["net_flow"] = inc - out
  d["out_in_ratio"] = out / (inc + 1)
  return d

X, Xt = feats(tr), feats(te)
```
### ***Preprocessing pipeline***
```Preprocessing pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
cat = ["gender", "region", "smartphone", "segment", "earning_pattern"]
num = [c for c in X.columns if c not in cat]

signed_log = FunctionTransformer(lambda a: np.sign(a) * np.log1p(np.abs(a)))
num_pipe = Pipeline([
    ("log", signed_log),
    ("scale", StandardScaler()),

])

preprocessor = ColumnTransformer([
    ("n", num_pipe, num),
    ("c", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
])
```
### ***model pipeline***
```model pipeline
from sklearn.linear_model import LogisticRegression
pipe=Pipeline([
    ("preprocess", preprocessor),
    ("m", LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced"))
```
### ***Validate with grouped***
```Validate with grouped
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

p= cross_val_predict(pipe, X, y, cv=GroupKFold(5), groups=groups, method="predict_proba")[:, 1]
print("ROC-AUC:", roc_auc_score(y, p))
])
```
### ***pick the threshold***
```pick the threshold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
ths = np.arange(0.1, 0.9, 0.02)
best = ths[np.argmax([f1_score(y, p>th) for th in ths])]
print("Best threshold:", best)
print(classification_report(y, p>=best))
print(confusion_matrix(y, p>=best))
```

### ***Save as prediction.csv
``` Save as prediction.csv
pipe.set_params(m__C=0.2)
pipe.fit(X, y)
prob = pipe.predict_proba(Xt)[:, 1]

pd.DataFrame({
    "ID": ids,
    "liquidity_stress_next_30d": (prob >= best).astype(int),
    "probability": prob,
}).to_csv("predictions.csv", index=False)
```

### extracts feature names from a scikit-learn Pipeline (typically used for Logistic Regression), calculates the odds ratios for every feature, and prints the top 10 features with the strongest positive and negative effects on the target outcome.

```testing
names = num + list(pipe["preprocess"].named_transformers_["c"].get_feature_names_out(cat))
odd = pd.Series(np.exp(pipe["m"].coef_[0]), index=names).sort_values(ascending=False)
print(odd.head(10))
print(odd.tail(10))
```
### trains a scikit-learn machine learning pipeline, extracts the learned weights (coefficients) from the Logistic Regression model, and visualizes the top 10 strongest predictors of financial stress.

```train the pipeline and visualizes top 10 strongest predictors
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# 1. Fit the complete pipeline on the training data
pipe.fit(X, y)

# 2. Extract feature names from the ColumnTransformer preprocessor
preprocessor_step = pipe.named_steps['preprocess']

# Get numerical feature names
num_features = num

# Get encoded categorical feature names
cat_encoder = preprocessor_step.named_transformers_['c']
cat_features = list(cat_encoder.get_feature_names_out(cat))

# All feature names in order of the preprocessor output
all_features = num_features + cat_features

# 3. Retrieve coefficients from the Logistic Regression model
coefficients = pipe.named_steps['m'].coef_[0]

# 4. Create a DataFrame to map features to coefficients
importance_df = pd.DataFrame({
    'Feature': all_features,
    'Coefficient': coefficients,
    'Absolute_Importance': np.abs(coefficients)
})

# Sort by absolute importance to find the strongest predictors
top_10_features = importance_df.sort_values(by='Absolute_Importance', ascending=False).head(10)

# 5. Plot the feature importance
plt.figure(figsize=(10, 6))
sns.barplot(
    x='Coefficient',
    y='Feature',
    data=top_10_features,
    palette='coolwarm',
    hue='Feature',
    legend=False
)
plt.title('Top 10 Most Important Features (Logistic Regression Coefficients)', fontsize=14)
plt.xlabel('Coefficient Value (Positive = Predicts Stress, Negative = Predicts No Stress)', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
plt.tight_layout()
plt.show()

# Display as table
display(top_10_features[['Feature', 'Coefficient', 'Absolute_Importance']])
```
Since num_pipe applies StandardScaler(), all numerical features are on the same scale (mean 0, standard deviation 1). That makes comparing their coefficient sizes directly like this statistically valid! However, one-hot encoded categorical features (which are 0 or 1) are on a slightly different scale than standardized continuous features (which can range from -3 to +3).

### ***Kernel Density Estimate (KDE) plot to compare how a customer's daily balance volatility (bal_std) differs between those who experience liquidity stress and those who don't.***
```
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Create a temporary DataFrame combining the feature 'bal_std' from X and the target 'y'
plot_df = pd.DataFrame({
    'bal_std': X['bal_std'],
    'Liquidity Stress': y.map({0: 'No Stress (0)', 1: 'Stress (1)'})
})

plt.figure(figsize=(12, 6))
# Plotting distribution using KDE plot
sns.kdeplot(
    data=plot_df,
    x='bal_std',
    hue='Liquidity Stress',
    fill=True,
    common_norm=False,
    palette='coolwarm',
    alpha=0.5,
    linewidth=2
)

plt.title('Distribution of Balance Standard Deviation (bal_std) by Liquidity Stress', fontsize=14)
plt.xlabel('Standard Deviation of Daily Average Balance (bal_std)', fontsize=12)
plt.ylabel('Density', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
```
Separated peaks: If the Stress (1) curve is shifted noticeably to the right of the No Stress (0) curve, higher balance volatility strongly signals upcoming liquidity stress.

Heavy overlap: If both curves sit directly on top of each other, bal_std alone doesn't cleanly separate the two groups (though it may still help when combined with other features).

Skewness: Financial balance data is often heavily right-skewed (a few users have huge balance swings), which can compress the main peaks near zero.

### ***creates a side-by-side two-panel visualization comparing Month 4 total deposit values (m4_deposit_total_value) across customers with and without liquidity stress, using log scaling and log1p transformation to handle heavy financial skewness.***

```
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Create a temporary DataFrame for plotting
plot_df = pd.DataFrame({
    'm4_deposit_total_value': X['m4_deposit_total_value'],
    'Liquidity Stress': y.map({0: 'No Stress (0)', 1: 'Stress (1)'})
})

# Apply a log1p transformation to handle skewed values beautifully
plot_df['log_m4_deposit_total_value'] = np.log1p(plot_df['m4_deposit_total_value'])

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Subplot 1: Boxplot on raw scale (focused on central range)
sns.boxplot(
    data=plot_df,
    x='Liquidity Stress',
    y='m4_deposit_total_value',
    palette='coolwarm',
    hue='Liquidity Stress',
    legend=False,
    ax=axes[0]
)
axes[0].set_title('Month 4 Deposit Values by Stress Group (Raw Scale)')
axes[0].set_ylabel('Total Month 4 Deposit Value')
axes[0].set_yscale('log') # Use log scale on y-axis due to extreme outliers

# Subplot 2: KDE Plot of Log-Transformed values
sns.kdeplot(
    data=plot_df,
    x='log_m4_deposit_total_value',
    hue='Liquidity Stress',
    fill=True,
    common_norm=False,
    palette='coolwarm',
    alpha=0.5,
    linewidth=2,
    ax=axes[1]
)
axes[1].set_title('Distribution of Log(Month 4 Deposit Value) by Stress Group')
axes[1].set_xlabel('Log(Month 4 Deposit Value + 1)')
axes[1].set_ylabel('Density')

plt.tight_layout()
plt.show()
```
Median & IQR shift (axes[0]): If the box and median line for Stress (1) sit lower than for No Stress (0), lower Month 4 deposit inflows are associated with liquidity stress.

Shape & tail differences (axes[1]): Look for shifts in peak location, bimodality (two peaks, e.g., zero/near-zero depositors vs. active depositors), or heavier lower tails in the stressed group.

Note on 0 values: If there are exact 0 values, set_yscale('log') on the raw boxplot can occasionally warn or clip zeros depending on your matplotlib version—if that happens, you can plot log_m4_deposit_total_value on the boxplot too for complete consistency with the KDE plot.

### Grouped summary table comparing the mean and standard deviation of key financial features between customers with and without liquidity stress.
```
# Combine features and target into a temporary DataFrame
summary_data = X.copy()
summary_data['Liquidity_Stress'] = y

# Select key features of interest to summarize
features_to_summarize = [
    'bal_std',
    'bal_mean',
    'm4_deposit_total_value',
    'm1_deposit_total_value',
    'm1_daily_avg_bal',
    'm2_daily_avg_bal',
    'm3_daily_avg_bal',
    'net_flow'
]

# Group by Liquidity_Stress and calculate mean and standard deviation
summary_stats_table = summary_data.groupby('Liquidity_Stress')[features_to_summarize].agg(['mean', 'std']).T

# Rename the index columns for prettier display
summary_stats_table.columns = ['No Stress (0)', 'Stress (1)']

display(summary_stats_table)
```
Mean vs. Std: Financial balances and deposits are often right-skewed, so a high std relative to mean signals heavy dispersion or extreme outliers. Comparing the median (via .agg(['median', 'mean', 'std'])) alongside the mean is a great sanity check when skewness is large.

Trajectory across months: Looking across m1_daily_avg_bal, m2_daily_avg_bal, and m3_daily_avg_bal (alongside m1_deposit_total_value vs. m4_deposit_total_value) helps spot whether stressed customers have lower balances overall or a downward trend leading into stress.

### ***side-by-side two-dimensional visualization exploring how net cash flow (net_flow) and daily balance volatility (bal_std) relate to each other—and how they separate customers with and without liquidity stress.***

```
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Create a temporary dataframe combining our key variables
plot_df = pd.DataFrame({
    'net_flow': X['net_flow'],
    'bal_std': X['bal_std'],
    'Liquidity_Stress': y.map({0: 'No Stress (0)', 1: 'Stress (1)'})
})

# Apply signed log transformation to visualize skewed distributions cleanly
plot_df['log_net_flow'] = np.sign(plot_df['net_flow']) * np.log1p(np.abs(plot_df['net_flow']))
plot_df['log_bal_std'] = np.log1p(plot_df['bal_std'])

# Create a multi-plot layout to analyze relationships via scatter plots and joint KDEs
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Subplot 1: Scatter plot with alpha to handle density
sns.scatterplot(
    data=plot_df.sample(n=10000, random_state=42) if len(plot_df) > 10000 else plot_df,
    x='log_net_flow',
    y='log_bal_std',
    hue='Liquidity_Stress',
    palette='coolwarm',
    alpha=0.4,
    ax=axes[0]
)
axes[0].set_title('Scatter Plot: Log(Net Flow) vs Log(Bal Std) [Sampled]')
axes[0].set_xlabel('Signed Log of Net Cash Flow')
axes[0].set_ylabel('Log of Balance Standard Deviation')
axes[0].grid(True, linestyle='--', alpha=0.5)

# Subplot 2: Joint density approximation using a 2D contour/KDE map
sns.kdeplot(
    data=plot_df,
    x='log_net_flow',
    y='log_bal_std',
    hue='Liquidity_Stress',
    fill=False,
    levels=10,
    thresh=0.05,
    palette='coolwarm',
    alpha=0.8,
    linewidths=2,
    ax=axes[1]
)
axes[1].set_title('Density Contour Map: Net Flow vs Balance Volatility')
axes[1].set_xlabel('Signed Log of Net Cash Flow')
axes[1].set_ylabel('Log of Balance Standard Deviation')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
```
Cluster shifts: Compare where the Stress (1) contour rings sit relative to No Stress (0)—for instance, negative log_net_flow paired with higher log_bal_std highlights customers with net cash outflows and wider balance swings.

Detail vs. overview: The scatter plot shows individual observations and spread within a random sample, while the contour map summarizes the smoothed density peaks across the dataset.
