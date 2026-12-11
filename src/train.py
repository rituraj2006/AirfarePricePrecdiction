"""Model training, comparison, and evaluation for Airfare Component Price Estimation (SIH26056)."""

from pathlib import Path
import time

import joblib
from lightgbm import LGBMRegressor
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Clean_Dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

TARGET_COL = "price"
NOMINAL_COLS = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
]
ORDINAL_COLS = ["stops", "class"]
ORDINAL_CATEGORIES = [
    ["zero", "one", "two_or_more"],
    ["Economy", "Business"],
]
NUMERICAL_COLS = ["duration", "days_left"]
FEATURE_COLS = NOMINAL_COLS + ORDINAL_COLS + NUMERICAL_COLS

RANDOM_STATE = 42
PLOT_SAMPLE_SIZE = 5000


def load_and_split_data(
    path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load dataset, drop index/high-cardinality columns, and create 80/20 split."""
    df = pd.read_csv(path)
    drop_cols = [col for col in ("Unnamed: 0", "flight") if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer preprocessing pipeline."""
    return ColumnTransformer(
        transformers=[
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
            ("ordinal", OrdinalEncoder(categories=ORDINAL_CATEGORIES), ORDINAL_COLS),
            ("numerical", StandardScaler(), NUMERICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, object]:
    """Instantiate candidate regression estimators."""
    return {
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def _clean_feature_name(raw_name: str) -> str:
    """Convert transformed ColumnTransformer feature names into readable labels."""
    special_map = {
        "stops": "Stops (Ordinal)",
        "class": "Cabin Class (Economy/Business)",
        "duration": "Flight Duration (hrs)",
        "days_left": "Days Left Before Departure",
    }
    if raw_name in special_map:
        return special_map[raw_name]

    for prefix in NOMINAL_COLS:
        token = f"{prefix}_"
        if raw_name.startswith(token):
            category = raw_name[len(token) :].replace("_", " ")
            label = prefix.replace("_", " ").title()
            return f"{label}: {category}"

    return raw_name.replace("_", " ").title()


def _comma_formatter(x: float, _pos: int) -> str:
    return f"{x:,.0f}"


def _save_figure(fig: plt.Figure, filename: str, output_dir: Path = PLOTS_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Fit all model pipelines and evaluate MAE, RMSE, and R2 on the test set."""
    results: list[dict[str, float | str]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in build_models().items():
        print(f"Training {name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        y_pred = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append(
            {
                "Model": name,
                "MAE": round(float(mae), 2),
                "RMSE": round(float(rmse), 2),
                "R2": round(float(r2), 4),
                "Train_Time_Sec": round(elapsed, 2),
            }
        )
        fitted_pipelines[name] = pipeline
        predictions[name] = y_pred
        print(
            f"  -> MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.4f} "
            f"({elapsed:.2f}s)"
        )

    comparison_df = pd.DataFrame(results).sort_values("RMSE", ascending=True).reset_index(drop=True)
    return comparison_df, fitted_pipelines, predictions


def generate_explainability_plots(
    best_model_name: str,
    best_tree_name: str,
    fitted_pipelines: dict[str, Pipeline],
    y_test: pd.Series,
    y_pred_best: np.ndarray,
) -> list[Path]:
    """Create feature importance, predicted vs actual, and residual error plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    price_fmt = FuncFormatter(_comma_formatter)
    saved_plots: list[Path] = []

    # 1. Top 15 feature importances from the best tree-based model
    tree_pipeline = fitted_pipelines[best_tree_name]
    feature_names = [
        _clean_feature_name(col)
        for col in tree_pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    raw_importances = np.asarray(tree_pipeline.named_steps["regressor"].feature_importances_, dtype=float)
    total_importance = raw_importances.sum()
    norm_importances = raw_importances / total_importance if total_importance > 0 else raw_importances

    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": norm_importances})
        .sort_values("Importance", ascending=False)
        .head(15)
        .iloc[::-1]
    )

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(fi_df["Feature"], fi_df["Importance"] * 100, color="#2b6cb0")
    ax.set_title(
        f"Top 15 Feature Importances ({best_tree_name})",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Relative Importance (%)", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)
    for bar in ax.patches:
        width = bar.get_width()
        ax.annotate(
            f"{width:.1f}%",
            (width, bar.get_y() + bar.get_height() / 2.0),
            ha="left",
            va="center",
            fontsize=9,
            xytext=(4, 0),
            textcoords="offset points",
        )
    ax.set_xlim(0, (fi_df["Importance"].max() * 100) * 1.15)
    saved_plots.append(_save_figure(fig, "feature_importance.png"))

    # Shared random 5,000-row test sample for diagnostic plots
    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(PLOT_SAMPLE_SIZE, len(y_test))
    sample_idx = rng.choice(len(y_test), size=sample_n, replace=False)
    y_actual_sample = y_test.to_numpy()[sample_idx]
    y_pred_sample = np.asarray(y_pred_best)[sample_idx]
    residuals_sample = y_actual_sample - y_pred_sample

    # 2. Predicted vs Actual scatter plot
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(
        y_actual_sample,
        y_pred_sample,
        alpha=0.35,
        s=14,
        color="#2b6cb0",
        edgecolors="none",
        label="Test Sample (n=5,000)",
    )
    min_val = min(float(y_actual_sample.min()), float(y_pred_sample.min()))
    max_val = max(float(y_actual_sample.max()), float(y_pred_sample.max()))
    ax.plot([min_val, max_val], [min_val, max_val], "--", color="#dd6b20", linewidth=2, label="y = x (Ideal)")
    ax.set_title(
        f"Predicted vs. Actual Ticket Price ({best_model_name})",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Actual Price (INR)", fontsize=11)
    ax.set_ylabel("Predicted Price (INR)", fontsize=11)
    ax.xaxis.set_major_formatter(price_fmt)
    ax.yaxis.set_major_formatter(price_fmt)
    ax.legend(loc="upper left")
    saved_plots.append(_save_figure(fig, "predicted_vs_actual.png"))

    # 3. Residual error distribution plot
    res_mean = float(np.mean(residuals_sample))
    res_std = float(np.std(residuals_sample))
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(
        residuals_sample,
        bins=60,
        kde=True,
        color="#2b6cb0",
        alpha=0.45,
        ax=ax,
    )
    ax.axvline(0, color="#dd6b20", linestyle="--", linewidth=2, label="Zero Error")
    ax.set_title(
        f"Residual Error Distribution ({best_model_name}, n={sample_n:,})",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Residual Error: Actual - Predicted (INR)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.xaxis.set_major_formatter(price_fmt)
    ax.annotate(
        f"Mean: {res_mean:,.1f} INR\nStd Dev: {res_std:,.1f} INR",
        xy=(0.97, 0.92),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cbd5e0"},
    )
    ax.legend(loc="upper left")
    saved_plots.append(_save_figure(fig, "residuals.png"))

    return saved_plots


def main() -> None:
    print("Loading and splitting dataset...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    print(f"Train shape: {X_train.shape[0]:,} rows | Test shape: {X_test.shape[0]:,} rows\n")

    comparison_df, fitted_pipelines, predictions = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = OUTPUTS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print("\n" + "=" * 72)
    print("MODEL COMPARISON (SORTED BY LOWEST RMSE)")
    print("=" * 72)
    print(comparison_df.to_string(index=False))
    print(f"\nSaved comparison table to: {comparison_path}")

    best_model_name = str(comparison_df.iloc[0]["Model"])
    tree_models = [
        name
        for name in comparison_df["Model"]
        if hasattr(fitted_pipelines[str(name)].named_steps["regressor"], "feature_importances_")
    ]
    best_tree_name = str(tree_models[0])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "best_airfare_model.joblib"
    joblib.dump(fitted_pipelines[best_model_name], best_model_path)
    print(f"Saved best model ({best_model_name}) to: {best_model_path}")

    saved_plots = generate_explainability_plots(
        best_model_name=best_model_name,
        best_tree_name=best_tree_name,
        fitted_pipelines=fitted_pipelines,
        y_test=y_test,
        y_pred_best=predictions[best_model_name],
    )
    print("\nSaved explainability plots:")
    for plot_path in saved_plots:
        print(f" - {plot_path}")


if __name__ == "__main__":
    main()
