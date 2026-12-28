
# WEEK 3 - MACHINE LEARNING ALGORITHMS
# Linear Regression, Logistic Regression, Decision Trees,
# Random Forest, SVM, KNN and Hyperparameter Tuning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# DAY 1 - LINEAR REGRESSION
# =====================================================

print("\n========== DAY 1: LINEAR REGRESSION ==========")

# Load real dataset
data = load_diabetes()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train three models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1)
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append([name, mse, rmse, mae, r2])

    print("\nModel:", name)
    print("Coefficients:", model.coef_)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2 Score:", r2)

# Comparison table
results_df = pd.DataFrame(
    results,
    columns=["Model", "MSE", "RMSE", "MAE", "R2"]
)

print("\nRegression Model Comparison:")
print(results_df)

# Predicted vs Actual plot
plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Predicted vs Actual")
plt.show()

# Residual plot
residuals = y_test - y_pred

plt.figure(figsize=(6, 4))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color="red")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()


# =====================================================
# DAY 2 - LOGISTIC REGRESSION
# =====================================================

print("\n========== DAY 2: LOGISTIC REGRESSION ==========")

# Load classification dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =====================================================
# DAY 3 - DECISION TREE AND RANDOM FOREST
# =====================================================

print("\n========== DAY 3: DECISION TREE & RANDOM FOREST ==========")

# Train Decision Tree and Random Forest
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

tree_results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    tree_results.append([name, accuracy])

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print(classification_report(y_test, y_pred))

# Comparison
tree_df = pd.DataFrame(
    tree_results,
    columns=["Model", "Accuracy"]
)

print("\nTree Model Comparison:")
print(tree_df)


# =====================================================
# DAY 4 - SVM AND KNN
# =====================================================

print("\n========== DAY 4: SVM & KNN ==========")

models = {
    "SVM": SVC(kernel="linear", random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

svm_knn_results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    svm_knn_results.append([name, accuracy])

    print("\nModel:", name)
    print("Accuracy:", accuracy)

# Comparison table
svm_knn_df = pd.DataFrame(
    svm_knn_results,
    columns=["Model", "Accuracy"]
)

print("\nSVM and KNN Comparison:")
print(svm_knn_df)


# =====================================================
# DAY 5 - HYPERPARAMETER TUNING
# =====================================================

print("\n========== DAY 5: HYPERPARAMETER TUNING ==========")

# Grid Search
print("\n--- GRID SEARCH ---")

model = RandomForestClassifier(random_state=42)

param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [None, 5, 10]
}

grid_search = GridSearchCV(
    model,
    param_grid,
    cv=5,
    scoring="accuracy"
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Accuracy:", grid_search.best_score_)


# Random Search
print("\n--- RANDOMIZED SEARCH ---")

model = RandomForestClassifier(random_state=42)

param_dist = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5, 10]
}

random_search = RandomizedSearchCV(
    model,
    param_dist,
    n_iter=10,
    cv=5,
    scoring="accuracy",
    random_state=42
)

random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)
print("Best Accuracy:", random_search.best_score_)

print("\n========== WEEK 3 COMPLETED SUCCESSFULLY ==========")
