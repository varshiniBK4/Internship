
# WEEK 2: END-TO-END PREPROCESSING PIPELINE
# Titanic Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------

df = pd.read_csv(r"C:\Users\gemin\OneDrive\train (1).csv")
print(df.columns)

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Description:")
print(df.describe())

# ------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------

# Survival Distribution
sns.countplot(data=df, x="Survived")
plt.title("Survival Distribution")
plt.show()

# Age Distribution
sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.show()

# Survival by Gender
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.show()

# Correlation Heatmap
sns.heatmap(df.select_dtypes(include="number").corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ------------------------------------------------
# 3. OUTLIER DETECTION USING IQR
# ------------------------------------------------

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df["Fare"] < lower) | (df["Fare"] > upper)]

print("\nFare Outliers:")
print(len(outliers))

sns.boxplot(x=df["Fare"])
plt.title("Fare Outlier Detection")
plt.show()

# ------------------------------------------------
# 4. FEATURE ENGINEERING
# ------------------------------------------------

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = np.where(df["FamilySize"] == 1, 1, 0)

print("\nNew Features:")
print(df[["FamilySize", "IsAlone"]].head())

# Remove unnecessary columns
df = df.drop(
    ["PassengerId", "Name", "Ticket", "Cabin"],
    axis=1
)

# Separate features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# ------------------------------------------------
# 5. TRAIN TEST SPLIT
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ------------------------------------------------
# 6. CATEGORICAL ENCODING
# ------------------------------------------------

# Label Encoding
label = LabelEncoder()
sex_encoded = label.fit_transform(X_train["Sex"])

print("\nLabel Encoding:")
print(sex_encoded[:10])

# One Hot Encoding
onehot = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

embarked_encoded = onehot.fit_transform(
    X_train[["Embarked"]].fillna(
        X_train["Embarked"].mode()[0]
    )
)

print("\nOne Hot Encoding:")
print(embarked_encoded[:5])

# Ordinal Encoding
ordinal = OrdinalEncoder(
    categories=[[1, 2, 3]]
)

pclass_encoded = ordinal.fit_transform(
    X_train[["Pclass"]]
)

print("\nOrdinal Encoding:")
print(pclass_encoded[:10])

# ------------------------------------------------
# 7. FEATURE SCALING
# ------------------------------------------------

numeric = [
    "Age", "Fare", "SibSp", "Parch",
    "FamilySize", "IsAlone"
]

# Fill missing values before comparing scalers
imputer = SimpleImputer(strategy="median")
numeric_data = imputer.fit_transform(X_train[numeric])

standard = StandardScaler()
minmax = MinMaxScaler()
robust = RobustScaler()

standard_data = standard.fit_transform(numeric_data)
minmax_data = minmax.fit_transform(numeric_data)
robust_data = robust.fit_transform(numeric_data)

# Plot distributions
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

sns.boxplot(data=numeric_data, ax=axes[0, 0])
axes[0, 0].set_title("Before Scaling")

sns.boxplot(data=standard_data, ax=axes[0, 1])
axes[0, 1].set_title("Standard Scaling")

sns.boxplot(data=minmax_data, ax=axes[1, 0])
axes[1, 0].set_title("MinMax Scaling")

sns.boxplot(data=robust_data, ax=axes[1, 1])
axes[1, 1].set_title("Robust Scaling")

plt.tight_layout()
plt.show()

# ------------------------------------------------
# 8. END-TO-END PREPROCESSING
# ------------------------------------------------

categorical = ["Sex", "Embarked"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical),

    ("pclass", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[[1, 2, 3]]))
    ]), ["Pclass"])
])

# ------------------------------------------------
# 9. SELECT TOP 5 FEATURES
# ------------------------------------------------

selector = SelectKBest(score_func=f_classif, k=5)

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

selector.fit(X_train_processed, y_train)

scores = selector.scores_
top_indices = np.argsort(scores)[-5:][::-1]

print("\nTop 5 Features:")

for i in top_indices:
    print(feature_names[i], ":", round(scores[i], 2))

# ------------------------------------------------
# 10. HANDLING IMBALANCED DATA - SMOTE
# ------------------------------------------------

print("\nBefore SMOTE:")
print(y_train.value_counts())

X_selected = selector.transform(X_train_processed)

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(
    X_selected, y_train
)

print("\nAfter SMOTE:")
print(pd.Series(y_resampled).value_counts())

# ------------------------------------------------
# 11. COMPLETE MACHINE LEARNING PIPELINE
# ------------------------------------------------

pipeline = ImbPipeline([
    ("preprocessing", preprocessor),

    ("selection", SelectKBest(
        score_func=f_classif, k=5
    )),

    ("smote", SMOTE(random_state=42)),

    ("model", LogisticRegression(max_iter=1000))
])

# Train the model
pipeline.fit(X_train, y_train)

# Predictions
y_pred = pipeline.predict(X_test)

# ------------------------------------------------
# 12. MODEL EVALUATION
# ------------------------------------------------

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
sns.heatmap(confusion_matrix(y_test, y_pred),
            annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# ------------------------------------------------
# 13. CROSS VALIDATION
# ------------------------------------------------

cv_scores = cross_val_score(
    pipeline, X_train, y_train,
    cv=5, scoring="accuracy"
)

print("\nCross Validation Scores:")
print(cv_scores)

print("\nAverage Accuracy:")
print(cv_scores.mean())

# ------------------------------------------------
# 14. EXPORT PROCESSED DATA
# ------------------------------------------------

# Transform training and testing data
X_train_final = selector.transform(
    preprocessor.transform(X_train)
)

X_test_final = selector.transform(
    preprocessor.transform(X_test)
)

selected_names = feature_names[selector.get_support()]

train_output = pd.DataFrame(
    X_train_final, columns=selected_names
)

test_output = pd.DataFrame(
    X_test_final, columns=selected_names
)

train_output["Survived"] = y_train.to_numpy()
test_output["Survived"] = y_test.to_numpy()

train_output.to_csv("titanic_train_processed.csv", index=False)
test_output.to_csv("titanic_test_processed.csv", index=False)

print("\nProcessed datasets exported successfully!")

print("\nWEEK 2 COMPLETED SUCCESSFULLY!")
