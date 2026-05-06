# Feature-Engineering
Feature engineering is the process of cleaning, transforming and preparing raw data so a machine learning model can learn from it effectively. We can also create new features from existing ones to help the model learn better and make more accurate predictions.





### 1. Creating New Features

Raw count columns like `total_rooms` are not very useful on their own. A district with 10,000 rooms could be dense or sparse. Ratios tell a much more meaningful story.

```python
df['rooms_per_household']  = df['total_rooms']    / df['households']
df['bedrooms_per_room']    = df['total_bedrooms']  / df['total_rooms']
df['people_per_household'] = df['population']      / df['households']
df['bedrooms_per_person']  = df['total_bedrooms']  / df['population']
```

| New Feature | Formula | Why it matters |
|---|---|---|
| `rooms_per_household` | total_rooms / households | Measures average house size |
| `bedrooms_per_room` | total_bedrooms / total_rooms | Low ratio = spacious homes = higher value |
| `people_per_household` | population / households | Measures overcrowding |
| `bedrooms_per_person` | total_bedrooms / population | Combines supply with demand |

### 2. Handling Missing Values

`total_bedrooms` is the only column with missing values — **207 nulls** out of 20,640 rows.

We use the **median** instead of the mean because `total_bedrooms` has outliers that would distort the mean.

```python
df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

# recalculate bedrooms_per_room since it depends on total_bedrooms
df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']

# verify no nulls remain
df['total_bedrooms'].isnull().sum()  # should return 0
```

---

## Encoding Categorical Variables

Machine learning models understand numbers, not words. The column `ocean_proximity` contains text categories that must be converted into numbers before the model can process them.

```python
df['ocean_proximity'].unique()
# array(['NEAR BAY', '<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'ISLAND'])
```

### Types of Categorical Variables

| Type | Definition | Examples |
|---|---|---|
| Nominal | No natural order between categories | Gender, City, ocean_proximity |
| Ordinal | Has a natural order between categories | Education, Rating, Size |

### Encoding Methods

| Method | What it does | When to use | Limitation |
|---|---|---|---|
| Label Encoding | Assigns one number per category | Ordinal variables, Tree-based models | Implies false order on nominal data |
| One-Hot Encoding | Creates one binary column per category | Nominal variables, Linear models | Many categories = many columns |
| Ordinal Encoding | Maps categories to ordered integers | Ordinal data only | Wrong on nominal data |

### Label Encoding

```python
from sklearn.preprocessing import LabelEncoder

df_encoded = df.copy()
label_encoder = LabelEncoder()
df_encoded['ocean_proximity_label_encoded'] = label_encoder.fit_transform(df_encoded['ocean_proximity'])

# see the mapping
for i, category in enumerate(label_encoder.classes_):
    print(f"{category}: {i}")
```

**Output:**
```
<1H OCEAN: 0
INLAND: 1
ISLAND: 2
NEAR BAY: 3
NEAR OCEAN: 4
```

> **Note:** Label encoding assigns numbers alphabetically. This is only safe for tree-based models like Decision Trees, Random Forest and XGBoost. Never use it with Linear Regression, KNN or SVM on nominal data — the model will wrongly assume NEAR OCEAN (4) is greater than INLAND (1).

### One-Hot Encoding

```python
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

df_one_hot = df.copy()

one_hot_encoder = OneHotEncoder(sparse_output=False)
encode_features = one_hot_encoder.fit_transform(df_one_hot[['ocean_proximity']])

# convert to dataframe with proper column names
ohe_df = pd.DataFrame(
    encode_features,
    columns=one_hot_encoder.get_feature_names_out(['ocean_proximity'])
)

# attach to original dataframe
df_one_hot = pd.concat([df_one_hot, ohe_df], axis=1)

# drop the original text column
df_one_hot.drop(columns=['ocean_proximity'], inplace=True)
```

This replaces the single `ocean_proximity` column with 5 binary columns:

| ocean_proximity_<1H OCEAN | ocean_proximity_INLAND | ocean_proximity_ISLAND | ocean_proximity_NEAR BAY | ocean_proximity_NEAR OCEAN |
|---|---|---|---|---|
| 0 | 0 | 0 | 1 | 0 |
| 1 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 0 | 0 |

---

## Machine Learning Pipeline

A pipeline is a single object that automatically runs multiple data processing steps in the correct order without you having to do each step manually.

### Why Use a Pipeline

| Benefit | Explanation |
|---|---|
| Correct order | Steps always run in the right sequence |
| Prevents data leakage | Imputer and scaler only learn from training data, never test data |
| Cleaner code | One object replaces many manual steps |
| Easy to deploy | Save and reuse the entire workflow on new data |

### Building the Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

model = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('model', DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
    ))
])
```

> **Note:** No `StandardScaler` is needed here because Decision Trees split data by thresholds and do not measure distances. Scaling is only necessary for models like KNN, SVM and Linear Regression.

### Splitting Data and Training

```python
from sklearn.model_selection import train_test_split

# features and target
X = df_encoded[['longitude', 'latitude', 'housing_median_age', 'total_rooms',
                'total_bedrooms', 'population', 'households', 'median_income',
                'rooms_per_household', 'bedrooms_per_room', 'ocean_proximity_label_encoded']]

y = df_encoded['median_house_value']

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train the pipeline
model.fit(X_train, y_train)
```

---

## Hyperparameter Tuning

Hyperparameter tuning means finding the best settings for a model before it learns from data.

| Term | Who sets it | Example |
|---|---|---|
| Parameters | Learned by the model during training | weights, coefficients |
| Hyperparameters | Set by us before training | max_depth, min_samples_split, min_samples_leaf |

### Decision Tree Hyperparameters

| Hyperparameter | What it controls | Too low | Too high |
|---|---|---|---|
| `max_depth` | How many levels the tree grows | Underfitting | Overfitting |
| `min_samples_split` | Minimum rows needed to split a node | Overfitting | Underfitting |
| `min_samples_leaf` | Minimum rows required in a leaf node | Overfitting | Underfitting |

### GridSearchCV

GridSearchCV automatically tries every combination of hyperparameter values and returns the best one.

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'model__max_depth':         [5, 10, 15, 20],
    'model__min_samples_split': [5, 10, 20],
    'model__min_samples_leaf':  [5, 10, 20]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best hyperparameters:", grid_search.best_params_)
print("Best CV R² Score:    ", round(grid_search.best_score_, 4))
```

**Output:**
```
Best hyperparameters: {'model__max_depth': 15, 'model__min_samples_leaf': 20, 'model__min_samples_split': 5}
Best CV R² Score:     0.7363
```

4 × 3 × 3 = **36 combinations** were tested. GridSearchCV tested each combination 5 times using cross validation and returned the winner.

---

## Model Evaluation

### Metrics Used

**R² Score** — measures how well the model explains the data. Ranges from 0 to 1 where 1.0 is perfect.

**MAE (Mean Absolute Error)** — the average dollar amount the model was wrong by per prediction.

### Results

| | Original Model | Tuned Model |
|---|---|---|
| Training R² | 0.8171 | — |
| Test R² | 0.7350 | 0.7363 |
| Training MAE | $33,272 | — |
| Test MAE | $38,972 | — |

```python
from sklearn.metrics import mean_absolute_error, r2_score

y_pred_train = model.predict(X_train)
y_pred_test  = model.predict(X_test)

print("Training R² Score:", round(r2_score(y_train, y_pred_train), 4))
print("Test R² Score:    ", round(r2_score(y_test,  y_pred_test),  4))
print("Training MAE:     ", round(mean_absolute_error(y_train, y_pred_train), 2))
print("Test MAE:         ", round(mean_absolute_error(y_test,  y_pred_test),  2))
```

> The gap between Training R² (0.8171) and Test R² (0.7350) indicates mild overfitting. The model performs better on data it has already seen than on new unseen data — which is normal and expected.

---

## Key Takeaways

- **Feature engineering matters more than model choice** — creating meaningful ratio features like `rooms_per_household` gives the model much better signals than raw counts
- **Always fix missing values before training** — even 207 missing rows out of 20,640 can affect model performance
- **Match encoding to data type** — use one-hot encoding for nominal variables and ordinal encoding for ordered variables. Never use label encoding on nominal data with linear models
- **Pipelines prevent data leakage** — always fit your preprocessing steps on training data only, never on the full dataset
- **Hyperparameter tuning improves but does not transform** — tuning gave a small improvement from 0.7350 to 0.7363. Bigger gains come from better features or a stronger model like Random Forest
- **Always compare training vs test performance** — a large gap between the two means overfitting

---

*Dataset source: California Housing Dataset via sklearn.datasets*
