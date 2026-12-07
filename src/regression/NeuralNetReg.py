from pathlib import Path
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neural_network import MLPRegressor

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_regression

df_clean = general_preprocessing()
X_train, X_test, y_train, y_test, preprocessor = preprocess_regression(df_clean)

model = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    alpha=0.001,
    learning_rate_init=0.001,
    max_iter=200,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42,
)


cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}
cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

print("=== 5-Fold Cross-Validation Results (MLPRegressor) ===")
print(f"MAE:  {-cv_res['test_mae'].mean():.4f}")
print(f"MSE:  {-cv_res['test_mse'].mean():.4f}")
print(f"RMSE: {np.sqrt(-cv_res['test_mse']).mean():.4f}")
print(f"R2:   {cv_res['test_r2'].mean():.4f}")


model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== Final Test-Set Results (MLPRegressor) ===")
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")