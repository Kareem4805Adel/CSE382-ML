from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_regression, apply_pca


df_clean = general_preprocessing()
X_train, X_test, y_train, y_test, preprocessor = preprocess_regression(df_clean)

X_train_pca, X_test_pca, pca = apply_pca(X_train, X_test, n_components=0.99)
print(f"Features reduced from {X_train.shape[1]} -> {X_train_pca.shape[1]} PCA components\n")


model = LinearRegression()
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}
cv_res = cross_validate(model, X_train_pca, y_train, cv=cv, scoring=scoring)

print("=== 5-Fold Cross-Validation Results (with PCA) ===")
print(f"MAE:  {-cv_res['test_mae'].mean():.4f}")
print(f"MSE:  {-cv_res['test_mse'].mean():.4f}")
print(f"RMSE: {np.sqrt(-cv_res['test_mse']).mean():.4f}")
print(f"R2:   {cv_res['test_r2'].mean():.4f}")


model.fit(X_train_pca, y_train)
y_pred = model.predict(X_test_pca)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== Final Test-Set Results (with PCA) ===")
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")