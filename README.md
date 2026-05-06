# Feature-Engineering
Feature engineering is the process of cleaning, transforming and preparing raw data so a machine learning model can learn from it effectively. We can also create new features from existing ones to help the model learn better and make more accurate predictions.



1. Creating New Features
Raw count columns like total_rooms are not very useful on their own. A district with 10,000 rooms could be dense or sparse. Ratios tell a much more meaningful story.
pythondf['rooms_per_household']  = df['total_rooms']    / df['households']
df['bedrooms_per_room']    = df['total_bedrooms']  / df['total_rooms']
df['people_per_household'] = df['population']      / df['households']
df['bedrooms_per_person']  = df['total_bedrooms']  / df['population']
New FeatureFormulaWhy it mattersrooms_per_householdtotal_rooms / householdsMeasures average house sizebedrooms_per_roomtotal_bedrooms / total_roomsLow ratio = spacious homes = higher valuepeople_per_householdpopulation / householdsMeasures overcrowdingbedrooms_per_persontotal_bedrooms / populationCombines supply with demand
2. Handling Missing Values
total_bedrooms is the only column with missing values — 207 nulls out of 20,640 rows.
We use the median instead of the mean because total_bedrooms has outliers that would distort the mean.
pythondf['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

# recalculate bedrooms_per_room since it depends on total_bedrooms
df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']

# verify no nulls remain
df['total_bedrooms'].isnull().sum()  # should return 0

Encoding Categorical Variables
Machine learning models understand numbers, not words. The column ocean_proximity contains text categories that must be converted into numbers before the model can process them.
pythondf['ocean_proximity'].unique()
# array(['NEAR BAY', '<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'ISLAND'])
Types of Categorical Variables
TypeDefinitionExamplesNominalNo natural order between categoriesGender, City, ocean_proximityOrdinalHas a natural order between categoriesEducation, Rating, Size
Encoding Methods
MethodWhat it doesWhen to useLimitationLabel EncodingAssigns one number per categoryOrdinal variables, Tree-based modelsImplies false order on nominal dataOne-Hot EncodingCreates one binary column per categoryNominal variables, Linear modelsMany categories = many columnsOrdinal EncodingMaps categories to ordered integersOrdinal data onlyWrong on nominal data
Label Encoding
pythonfrom sklearn.preprocessing import LabelEncoder

df_encoded = df.copy()
label_encoder = LabelEncoder()
df_encoded['ocean_proximity_label_encoded'] = label_encoder.fit_transform(df_encoded['ocean_proximity'])

# see the mapping
for i, category in enumerate(label_encoder.classes_):
    print(f"{category}: {i}")
Output:
<1H OCEAN: 0
INLAND: 1
ISLAND: 2
NEAR BAY: 3
NEAR OCEAN: 4

Note: Label encoding assigns numbers alphabetically. This is only safe for tree-based models like Decision Trees, Random Forest and XGBoost. Never use it with Linear Regression, KNN or SVM on nominal data — the model will wrongly assume NEAR OCEAN (4) is greater than INLAND (1).

One-Hot Encoding
pythonfrom sklearn.preprocessing import OneHotEncoder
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
This replaces the single ocean_proximity column with 5 binary columns:
ocean_proximity_<1H OCEANocean_proximity_INLANDocean_proximity_ISLANDocean_proximity_NEAR BAYocean_proximity_NEAR OCEAN000101000001000

Machine Learning Pipeline
A pipeline is a single object that automatically runs multiple data processing steps in the correct order without you having to do each step manually.
Why Use a Pipeline
BenefitExplanationCorrect orderSteps always run in the right sequencePrevents data leakageImputer and scaler only learn from training data, never test dataCleaner codeOne object replaces many manual stepsEasy to deploySave and reuse the entire workflow on new data
Building the Pipeline
pythonfrom sklearn.pipeline import Pipeline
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

Note: No StandardScaler is needed here because Decision Trees split data by thresholds and do not measure distances. Scaling is only necessary for models like KNN, SVM and Linear Regression.

Splitting Data and Training
pythonfrom sklearn.model_selection import train_test_split

# features and target
X = df_encoded[['longitude', 'latitude', 'housing_median_age', 'total_rooms',
                'total_bedrooms', 'population', 'households', 'median_income',
                'rooms_per_household', 'bedrooms_per_room', 'ocean_proximity_label_encoded']]

y = df_encoded['median_house_value']

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train the pipeline
model.fit(X_train, y_train)

Hyperparameter Tuning
Hyperparameter tuning means finding the best settings for a model before it learns from data.
TermWho sets itExampleParametersLearned by the model during trainingweights, coefficientsHyperparametersSet by us before trainingmax_depth, min_samples_split, min_samples_leaf
Decision Tree Hyperparameters
HyperparameterWhat it controlsToo lowToo highmax_depthHow many levels the tree growsUnderfittingOverfittingmin_samples_splitMinimum rows needed to split a nodeOverfittingUnderfittingmin_samples_leafMinimum rows required in a leaf nodeOverfittingUnderfitting
GridSearchCV
GridSearchCV automatically tries every combination of hyperparameter values and returns the best one.
pythonfrom sklearn.model_selection import GridSearchCV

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
Output:
Best hyperparameters: {'model__max_depth': 15, 'model__min_samples_leaf': 20, 'model__min_samples_split': 5}
Best CV R² Score:     0.7363
4 × 3 × 3 = 36 combinations were tested. GridSearchCV tested each combination 5 times using cross validation and returned the winner.

Model Evaluation
Metrics Used
R² Score — measures how well the model explains the data. Ranges from 0 to 1 where 1.0 is perfect.
MAE (Mean Absolute Error) — the average dollar amount the model was wrong by per prediction.
Results
Original ModelTuned ModelTraining R²0.8171—Test R²0.73500.7363Training MAE$33,272—Test MAE$38,972—
pythonfrom sklearn.metrics import mean_absolute_error, r2_score

y_pred_train = model.predict(X_train)
y_pred_test  = model.predict(X_test)

print("Training R² Score:", round(r2_score(y_train, y_pred_train), 4))
print("Test R² Score:    ", round(r2_score(y_test,  y_pred_test),  4))
print("Training MAE:     ", round(mean_absolute_error(y_train, y_pred_train), 2))
print("Test MAE:         ", round(mean_absolute_error(y_test,  y_pred_test),  2))

The gap between Training R² (0.8171) and Test R² (0.7350) indicates mild overfitting. The model performs better on data it has already seen than on new unseen data — which is normal and expected.


Key Takeaways

Feature engineering matters more than model choice — creating meaningful ratio features like rooms_per_household gives the model much better signals than raw counts
Always fix missing values before training — even 207 missing rows out of 20,640 can affect model performance
Match encoding to data type — use one-hot encoding for nominal variables and ordinal encoding for ordered variables. Never use label encoding on nominal data with linear models
Pipelines prevent data leakage — always fit your preprocessing steps on training data only, never on the full dataset
Hyperparameter tuning improves but does not transform — tuning gave a small improvement from 0.7350 to 0.7363. Bigger gains come from better features or a stronger model like Random Forest
Always compare training vs test performance — a large gap between the two means overfitting
