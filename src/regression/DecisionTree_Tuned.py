import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_regression

df_clean = general_preprocessing()
X_train, X_test, y_train, y_test, preprocessor = preprocess_regression(df_clean)

base_dt = DecisionTreeRegressor(random_state=42)

param_grid = {
    "max_depth": [10, 15, 20, None],
    "min_samples_split": [2, 10, 20],
    "min_samples_leaf": [1, 5, 10],
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=base_dt,
    param_grid=param_grid,
    cv=cv,
    scoring={
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "r2": "r2",
    },
    refit="mse",
    n_jobs=-1,
    verbose=1,
)
grid.fit(X_train, y_train)

best_idx = grid.best_index_
cv_res = grid.cv_results_

print("\n=== Best Hyperparameters ===")
print(grid.best_params_)

print("\n=== Best 5-Fold Cross-Validation Results ===")
print(f"MAE:  {-cv_res['mean_test_mae'][best_idx]:.4f}")
print(f"MSE:  {-cv_res['mean_test_mse'][best_idx]:.4f}")
print(f"RMSE: {np.sqrt(-cv_res['mean_test_mse'][best_idx]):.4f}")
print(f"R2:   {cv_res['mean_test_r2'][best_idx]:.4f}")

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== Final Test-Set Results (GridSearchCV Best DecisionTreeRegressor) ===")
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")