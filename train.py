from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "forestfires.csv"
OUTPUTS = ROOT / "outputs"
SEED = 42


def make_model():
    preprocessing = ColumnTransformer(
        transformers=[
            ("calendar", OneHotEncoder(handle_unknown="ignore"), ["month", "day"])
        ],
        remainder="passthrough",
    )

    forest = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=4,
        random_state=SEED,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("forest", forest),
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def score(name, actual, predicted):
    return {
        "model": name,
        "mae_ha": mean_absolute_error(actual, predicted),
        "rmse_ha": np.sqrt(mean_squared_error(actual, predicted)),
    }


def main():
    df = pd.read_csv(DATA_FILE)
    OUTPUTS.mkdir(exist_ok=True)

    X = df.drop(columns="area")
    y = df["area"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )

    # The baseline uses one constant input and learns only from y_train.
    baseline_train = np.zeros((len(y_train), 1))
    baseline_test = np.zeros((len(y_test), 1))
    baseline = DummyRegressor(strategy="median")
    baseline.fit(baseline_train, y_train)
    baseline_pred = baseline.predict(baseline_test)

    model = make_model()
    model.fit(X_train, y_train)
    forest_pred = model.predict(X_test)

    metrics = pd.DataFrame([
        score("Median baseline", y_test, baseline_pred),
        score("Random Forest", y_test, forest_pred),
    ])
    metrics.to_csv(OUTPUTS / "metrics.csv", index=False)

    examples = X_test.copy()
    examples.insert(0, "row_id", X_test.index)
    examples["actual_area_ha"] = y_test.to_numpy()
    examples["predicted_area_ha"] = forest_pred
    examples["absolute_error_ha"] = np.abs(y_test.to_numpy() - forest_pred)
    examples.sort_values("row_id").to_csv(
        OUTPUTS / "test_predictions.csv", index=False
    )

    joblib.dump(model, OUTPUTS / "forest_fire_model.joblib")

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print("\nHeld-out test results in hectares:")
    print(metrics.round(3).to_string(index=False))
    print("\nSaved the metrics, test predictions, and trained model in outputs/.")


if __name__ == "__main__":
    main()