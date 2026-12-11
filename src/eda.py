"""Exploratory Data Analysis (EDA) for Airfare Component Price Estimation (SIH26056)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Clean_Dataset.csv"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

CLASS_PALETTE = {"Economy": "#2b6cb0", "Business": "#dd6b20"}
STOPS_ORDER = ["zero", "one", "two_or_more"]


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned airfare dataset and drop index column if present."""
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


def print_overview(df: pd.DataFrame) -> None:
    """Print dataset shape, schema, data quality metrics, stats, and category counts."""
    print("=" * 70)
    print("1. DATASET SHAPE, COLUMNS & DATA TYPES")
    print("=" * 70)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}\n")
    print("Data types:")
    print(df.dtypes.to_string())

    print("\n" + "=" * 70)
    print("2. MISSING VALUES & DUPLICATE ROWS")
    print("=" * 70)
    print("Missing values per column:")
    print(df.isna().sum().to_string())
    print(f"\nDuplicate rows: {df.duplicated().sum():,}")

    print("\n" + "=" * 70)
    print("3. NUMERICAL SUMMARY STATISTICS (duration, days_left, price)")
    print("=" * 70)
    num_cols = ["duration", "days_left", "price"]
    print(df[num_cols].describe().round(2).to_string())

    print("\n" + "=" * 70)
    print("4. VALUE COUNTS (airline, stops, class)")
    print("=" * 70)
    for col in ("airline", "stops", "class"):
        print(f"\n--- {col} ---")
        counts = df[col].value_counts(dropna=False)
        pcts = (df[col].value_counts(normalize=True, dropna=False) * 100).round(2)
        summary = pd.DataFrame({"count": counts, "percent": pcts})
        print(summary.to_string())


def _comma_formatter(x: float, _pos: int) -> str:
    return f"{x:,.0f}"


def _save_figure(fig: plt.Figure, filename: str, output_dir: Path = PLOTS_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_plots(df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> list[Path]:
    """Generate and save all high-resolution EDA plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    price_fmt = FuncFormatter(_comma_formatter)
    saved_paths: list[Path] = []

    # 1. Price distribution split by Economy vs Business
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(
        data=df,
        x="price",
        hue="class",
        hue_order=["Economy", "Business"],
        palette=CLASS_PALETTE,
        bins=50,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.4,
        ax=ax,
    )
    ax.set_title("Ticket Price Distribution by Cabin Class", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Price (INR)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.xaxis.set_major_formatter(price_fmt)
    saved_paths.append(_save_figure(fig, "price_distribution.png", output_dir))

    # 2. Price by airline, hue by class
    airline_order = (
        df.groupby("airline")["price"].median().sort_values(ascending=False).index.tolist()
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.boxplot(
        data=df,
        x="airline",
        y="price",
        hue="class",
        order=airline_order,
        hue_order=["Economy", "Business"],
        palette=CLASS_PALETTE,
        fliersize=1.5,
        linewidth=1.1,
        ax=ax,
    )
    ax.set_title("Ticket Price Across Airlines by Cabin Class", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Airline", fontsize=11)
    ax.set_ylabel("Price (INR)", fontsize=11)
    ax.yaxis.set_major_formatter(price_fmt)
    ax.legend(title="Class", loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    saved_paths.append(_save_figure(fig, "price_by_airline.png", output_dir))

    # 3. Average price vs days_left (1 to 50 days before departure), split by class
    days_df = (
        df[df["days_left"].between(1, 50)]
        .groupby(["days_left", "class"], as_index=False)["price"]
        .mean()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=days_df,
        x="days_left",
        y="price",
        hue="class",
        hue_order=["Economy", "Business"],
        palette=CLASS_PALETTE,
        marker="o",
        markersize=4,
        linewidth=2.2,
        ax=ax,
    )
    ax.set_title(
        "Average Ticket Price vs. Days Left Before Departure",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Days Left Before Departure", fontsize=11)
    ax.set_ylabel("Average Price (INR)", fontsize=11)
    ax.set_xlim(1, 50)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    ax.yaxis.set_major_formatter(price_fmt)
    ax.legend(title="Class", loc="upper right")
    saved_paths.append(_save_figure(fig, "price_vs_days_left.png", output_dir))

    # 4. Average price by number of stops
    stops_order = [s for s in STOPS_ORDER if s in df["stops"].unique()]
    stops_df = (
        df.groupby("stops", as_index=False)["price"]
        .mean()
        .set_index("stops")
        .reindex(stops_order)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(
        data=stops_df,
        x="stops",
        y="price",
        hue="stops",
        palette=["#3182ce", "#2b6cb0", "#1a365d"][: len(stops_df)],
        legend=False,
        ax=ax,
    )
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(
            f"{height:,.0f}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )
    ax.set_title("Average Ticket Price by Number of Stops", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Stops", fontsize=11)
    ax.set_ylabel("Average Price (INR)", fontsize=11)
    ax.set_ylim(0, stops_df["price"].max() * 1.15)
    ax.yaxis.set_major_formatter(price_fmt)
    saved_paths.append(_save_figure(fig, "price_by_stops.png", output_dir))

    return saved_paths


def print_insights(df: pd.DataFrame) -> None:
    """Compute and print the top 3 pricing insights observed in the dataset."""
    class_means = df.groupby("class")["price"].mean()
    econ_mean = class_means.get("Economy", float("nan"))
    bus_mean = class_means.get("Business", float("nan"))
    class_ratio = bus_mean / econ_mean if econ_mean else float("nan")

    days_means = df.groupby("days_left")["price"].mean()
    day_1_mean = days_means.loc[days_means.index.min()]
    day_max = days_means.index.max()
    day_max_mean = days_means.loc[day_max]
    urgency_pct = ((day_1_mean - day_max_mean) / day_max_mean) * 100

    stops_means = df.groupby("stops")["price"].mean()
    zero_stop_mean = stops_means.get("zero", float("nan"))
    one_stop_mean = stops_means.get("one", float("nan"))
    two_stop_mean = stops_means.get("two_or_more", float("nan"))

    airline_means = df.groupby("airline")["price"].mean().sort_values(ascending=False)
    top_airline = airline_means.index[0]
    top_airline_mean = airline_means.iloc[0]
    low_airline = airline_means.index[-1]
    low_airline_mean = airline_means.iloc[-1]

    print("\n" + "=" * 70)
    print("5. TOP 3 PRICING INSIGHTS")
    print("=" * 70)
    print(
        f"1. Cabin class is the dominant price driver: Business class averages "
        f"{bus_mean:,.2f} INR vs. {econ_mean:,.2f} INR for Economy "
        f"({class_ratio:.2f}x higher on average)."
    )
    print(
        f"2. Booking urgency causes a sharp last-minute fare surge: average price "
        f"rises from {day_max_mean:,.2f} INR at {day_max} days left to "
        f"{day_1_mean:,.2f} INR at {days_means.index.min()} day left "
        f"(+{urgency_pct:.1f}%)."
    )
    print(
        f"3. Stops and carrier tier create wide fare dispersion: one-stop flights "
        f"average {one_stop_mean:,.2f} INR vs. {zero_stop_mean:,.2f} INR for nonstop "
        f"(two-or-more stops: {two_stop_mean:,.2f} INR), while across airlines "
        f"{top_airline} averages {top_airline_mean:,.2f} INR vs. {low_airline_mean:,.2f} INR "
        f"for {low_airline} (reflecting Business-class availability on full-service carriers)."
    )


def main() -> None:
    df = load_dataset()
    print_overview(df)
    saved = generate_plots(df)
    print("\nSaved plots:")
    for path in saved:
        print(f" - {path}")
    print_insights(df)


if __name__ == "__main__":
    main()
