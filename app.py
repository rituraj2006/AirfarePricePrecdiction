"""Interactive Streamlit Dashboard for Airfare Component Price Estimation (INT395, SIH26056)."""

from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_airfare_model.joblib"
COMPARISON_PATH = PROJECT_ROOT / "outputs" / "model_comparison.csv"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

AIRLINES = ["Vistara", "Air_India", "Indigo", "GO_FIRST", "AirAsia", "SpiceJet"]
CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
TIME_SLOTS = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
STOPS_OPTIONS = ["zero", "one", "two_or_more"]
CLASS_OPTIONS = ["Economy", "Business"]
BUSINESS_AIRLINES = {"Vistara", "Air_India"}

STOPS_LABELS = {
    "zero": "Non-stop (0 stops)",
    "one": "1 Stop",
    "two_or_more": "2+ Stops",
}

st.set_page_config(
    page_title="Airfare Price Estimator",
    page_icon="✈️",
    layout="wide",
)


def inject_custom_css() -> None:
    """Apply custom CSS for rounded metric cards, hero banner, and clean tabs."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
            color: #ffffff;
            padding: 1.65rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #e0f2fe;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
            letter-spacing: 0.03em;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 750;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            color: #dbeafe;
            margin: 0 0 0.9rem 0;
        }
        .hero-stats {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .hero-stat-pill {
            background: rgba(15, 23, 42, 0.38);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            padding: 0.45rem 0.85rem;
            font-size: 0.86rem;
            color: #f8fafc;
        }
        .kpi-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-left: 4px solid #0284c7;
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .kpi-card.accent-green {
            border-left-color: #16a34a;
        }
        .kpi-card.accent-amber {
            border-left-color: #d97706;
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.75;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 750;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.84rem;
            opacity: 0.8;
        }
        .alt-card {
            background: rgba(148, 163, 184, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .alt-rank {
            font-size: 0.78rem;
            font-weight: 700;
            color: #0284c7;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .alt-title {
            font-size: 1.08rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .alt-meta {
            font-size: 0.88rem;
            opacity: 0.82;
            margin-bottom: 0.65rem;
        }
        .alt-price {
            font-size: 1.45rem;
            font-weight: 750;
            margin-bottom: 0.2rem;
        }
        .savings-badge {
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: rgba(22, 163, 74, 0.15);
            color: #16a34a;
        }
        .savings-badge.neutral {
            background: rgba(100, 116, 139, 0.16);
            color: #64748b;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            padding-bottom: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            padding: 0.6rem 1.15rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model():
    """Load the trained scikit-learn + XGBoost pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_comparison_data() -> pd.DataFrame:
    """Load model evaluation metrics from CSV."""
    return pd.read_csv(COMPARISON_PATH)


def _format_label(value: str) -> str:
    return value.replace("_", " ")


def render_hero(comparison_df: pd.DataFrame) -> None:
    """Render the top hero banner with winning model highlights."""
    best_row = comparison_df.sort_values("RMSE", ascending=True).iloc[0]
    best_name = str(best_row["Model"])
    best_r2 = float(best_row["R2"])
    best_rmse = float(best_row["RMSE"])
    best_mae = float(best_row["MAE"])

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">INT395 Supervised Learning • SIH26056</div>
            <h1 class="hero-title">✈️ Airfare Component Price Estimator</h1>
            <p class="hero-subtitle">
                Supervised Learning Regression • Powered by {best_name} (R² = {best_r2:.4f})
            </p>
            <div class="hero-stats">
                <div class="hero-stat-pill"><strong>Winning Model:</strong> {best_name}</div>
                <div class="hero-stat-pill"><strong>Test MAE:</strong> ₹{best_mae:,.0f}</div>
                <div class="hero-stat-pill"><strong>Test RMSE:</strong> ₹{best_rmse:,.0f}</div>
                <div class="hero-stat-pill"><strong>Test R²:</strong> {best_r2:.4f}</div>
                <div class="hero-stat-pill"><strong>Training Dataset:</strong> 300,153 flights</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_feature_row(
    airline: str,
    source_city: str,
    destination_city: str,
    departure_time: str,
    arrival_time: str,
    stops: str,
    cabin_class: str,
    duration: float,
    days_left: int,
) -> dict[str, object]:
    """Build a single feature dictionary matching the training pipeline schema."""
    return {
        "airline": airline,
        "source_city": source_city,
        "destination_city": destination_city,
        "departure_time": departure_time,
        "arrival_time": arrival_time,
        "stops": stops,
        "class": cabin_class,
        "duration": float(duration),
        "days_left": int(days_left),
    }


def render_tab_estimator(model, mae_error: float) -> None:
    """Tab 1: Live Fare Estimator, Booking-Window Trend, and Smart Savings."""
    st.subheader("Configure Flight Itinerary")
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            airline = st.selectbox(
                "Airline",
                options=AIRLINES,
                index=0,
                format_func=_format_label,
            )
            source_city = st.selectbox("Source City", options=CITIES, index=0)
            destination_city = st.selectbox("Destination City", options=CITIES, index=1)

        with col2:
            departure_time = st.selectbox(
                "Departure Time",
                options=TIME_SLOTS,
                index=1,
                format_func=_format_label,
            )
            arrival_time = st.selectbox(
                "Arrival Time",
                options=TIME_SLOTS,
                index=2,
                format_func=_format_label,
            )
            stops = st.selectbox(
                "Stops",
                options=STOPS_OPTIONS,
                index=0,
                format_func=lambda s: STOPS_LABELS[s],
            )

        with col3:
            cabin_class = st.radio(
                "Cabin Class",
                options=CLASS_OPTIONS,
                index=0,
                horizontal=True,
            )
            duration = st.slider(
                "Flight Duration (hours)",
                min_value=0.8,
                max_value=40.0,
                value=2.25,
                step=0.25,
            )
            days_left = st.slider(
                "Days Left Before Departure",
                min_value=1,
                max_value=50,
                value=15,
                step=1,
            )

    if source_city == destination_city:
        st.warning(
            "Source City and Destination City are the same. Please select two distinct cities for a realistic route estimate."
        )

    if cabin_class == "Business" and airline not in BUSINESS_AIRLINES:
        st.info(
            f"Note: Historical training data only contains Business-class fares for Vistara and Air India. "
            f"Estimates for {_format_label(airline)} in Business class extrapolate from Economy patterns."
        )

    base_row = build_feature_row(
        airline=airline,
        source_city=source_city,
        destination_city=destination_city,
        departure_time=departure_time,
        arrival_time=arrival_time,
        stops=stops,
        cabin_class=cabin_class,
        duration=duration,
        days_left=days_left,
    )

    # Predict 1..50 day booking window in one batch
    days_range = list(range(1, 51))
    window_rows = [{**base_row, "days_left": d} for d in days_range]
    window_preds = np.clip(model.predict(pd.DataFrame(window_rows)), 0, None)
    window_df = pd.DataFrame({"days_left": days_range, "predicted_price": window_preds})

    selected_fare = float(window_df.loc[window_df["days_left"] == days_left, "predicted_price"].iloc[0])
    low_est = max(0.0, selected_fare - mae_error)
    high_est = selected_fare + mae_error

    min_idx = int(window_df["predicted_price"].idxmin())
    best_day = int(window_df.loc[min_idx, "days_left"])
    min_fare = float(window_df.loc[min_idx, "predicted_price"])
    diff_from_min = selected_fare - min_fare
    pct_above_min = (diff_from_min / min_fare * 100.0) if min_fare > 0 else 0.0

    if diff_from_min <= 100 or pct_above_min <= 2.0:
        signal_value = "Optimal Window"
        signal_sub = f"Within 2% of lowest fare (Day {best_day}: ₹{min_fare:,.0f})"
        signal_accent = "accent-green"
    else:
        signal_value = f"+₹{diff_from_min:,.0f} (+{pct_above_min:.1f}%)"
        signal_sub = f"Cheapest in window: Day {best_day} at ₹{min_fare:,.0f}"
        signal_accent = "accent-amber"

    st.markdown("### Estimated Fare Breakdown")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Estimated Fare</div>
                <div class="kpi-value">₹{selected_fare:,.0f}</div>
                <div class="kpi-sub">{_format_label(airline)} • {cabin_class} • {STOPS_LABELS[stops]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Expected Price Range</div>
                <div class="kpi-value">± ₹{mae_error:,.0f}</div>
                <div class="kpi-sub">₹{low_est:,.0f} – ₹{high_est:,.0f} (XGBoost test MAE)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card {signal_accent}">
                <div class="kpi-label">Booking Window Signal</div>
                <div class="kpi-value">{signal_value}</div>
                <div class="kpi-sub">{signal_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Historical Booking-Window Trend")
    fig_window = go.Figure()
    fig_window.add_trace(
        go.Scatter(
            x=window_df["days_left"],
            y=window_df["predicted_price"],
            mode="lines",
            name="Predicted Fare",
            line={"color": "#0284c7", "width": 3},
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.12)",
            hovertemplate="<b>%{x} days left</b><br>Estimated Fare: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig_window.add_trace(
        go.Scatter(
            x=[best_day],
            y=[min_fare],
            mode="markers",
            name=f"Window Minimum (Day {best_day})",
            marker={"color": "#16a34a", "size": 10, "symbol": "diamond"},
            hovertemplate=f"<b>Lowest in Window (Day {best_day})</b><br>Fare: ₹{min_fare:,.0f}<extra></extra>",
        )
    )
    fig_window.add_trace(
        go.Scatter(
            x=[days_left],
            y=[selected_fare],
            mode="markers",
            name=f"Selected (Day {days_left})",
            marker={
                "color": "#ea580c",
                "size": 13,
                "line": {"color": "#ffffff", "width": 2},
            },
            hovertemplate=f"<b>Selected Day ({days_left} days left)</b><br>Fare: ₹{selected_fare:,.0f}<extra></extra>",
        )
    )
    fig_window.add_vline(
        x=days_left,
        line_width=1.5,
        line_dash="dash",
        line_color="#ea580c",
    )
    fig_window.add_annotation(
        x=days_left,
        y=selected_fare,
        text=f"Day {days_left}: ₹{selected_fare:,.0f}",
        showarrow=True,
        arrowhead=2,
        ax=0,
        ay=-36,
        bgcolor="#ea580c",
        font={"color": "#ffffff", "size": 12},
        borderpad=5,
    )
    fig_window.update_layout(
        height=400,
        margin={"l": 20, "r": 20, "t": 25, "b": 20},
        xaxis_title="Days Left Before Departure",
        yaxis_title="Estimated Price (₹)",
        yaxis_tickprefix="₹",
        yaxis_tickformat=",",
        xaxis={"dtick": 5, "range": [0.5, 50.5]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="x unified",
    )
    st.plotly_chart(fig_window, width="stretch")
    st.caption(
        "Note: Based on historical booking-window patterns; does not account for festivals, weekends, or live seat availability."
    )

    st.markdown("### Smart Savings: Cheaper Alternatives")
    alt_rows = [
        {**base_row, "airline": alt_airline, "departure_time": alt_dep}
        for alt_airline, alt_dep in product(AIRLINES, TIME_SLOTS)
    ]
    alt_df = pd.DataFrame(alt_rows)
    alt_df["estimated_fare"] = np.clip(model.predict(alt_df), 0, None)
    alt_df["savings"] = selected_fare - alt_df["estimated_fare"]
    top_3 = alt_df.sort_values("estimated_fare", ascending=True).head(3).reset_index(drop=True)

    c_alts = st.columns(3)
    for idx, row in top_3.iterrows():
        alt_fare = float(row["estimated_fare"])
        savings = float(row["savings"])
        alt_air_label = _format_label(str(row["airline"]))
        alt_dep_label = _format_label(str(row["departure_time"]))

        if savings > 1:
            savings_html = f'<span class="savings-badge">Save ₹{savings:,.0f}</span>'
        else:
            savings_html = '<span class="savings-badge neutral">₹0 (Matches Best)</span>'

        with c_alts[idx]:
            st.markdown(
                f"""
                <div class="alt-card">
                    <div class="alt-rank">Option #{idx + 1}</div>
                    <div class="alt-title">{alt_air_label}</div>
                    <div class="alt-meta">Departure: {alt_dep_label}</div>
                    <div class="alt-price">₹{alt_fare:,.0f}</div>
                    {savings_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    display_top3 = pd.DataFrame(
        {
            "Airline": top_3["airline"].map(_format_label),
            "Departure Time": top_3["departure_time"].map(_format_label),
            "Estimated Fare (₹)": top_3["estimated_fare"].map(lambda v: f"₹{v:,.0f}"),
            "Potential Savings": top_3["savings"].map(
                lambda s: f"₹{s:,.0f}" if s > 1 else "₹0"
            ),
        }
    )
    st.dataframe(display_top3, width="stretch", hide_index=True)


def render_tab_comparison(comparison_df: pd.DataFrame) -> None:
    """Tab 2: Model comparison table, Plotly bar charts, and error diagnostics."""
    st.subheader("Supervised Regression Benchmark (Test Set: 60,031 Flights)")

    best_model_name = str(comparison_df.sort_values("RMSE", ascending=True).iloc[0]["Model"])

    def _highlight_best(row: pd.Series) -> list[str]:
        if row["Model"] == best_model_name:
            return ["background-color: rgba(2, 132, 199, 0.18); font-weight: 700;"] * len(row)
        return [""] * len(row)

    styled_df = (
        comparison_df.style.apply(_highlight_best, axis=1)
        .format(
            {
                "MAE": "₹{:,.2f}",
                "RMSE": "₹{:,.2f}",
                "R2": "{:.4f}",
                "Train_Time_Sec": "{:.2f}s",
            }
        )
    )
    st.dataframe(styled_df, width="stretch", hide_index=True)

    st.markdown("### Metric Comparison Across Models")
    colors = [
        "#0284c7" if model_name == best_model_name else "#94a3b8"
        for model_name in comparison_df["Model"]
    ]

    m1, m2, m3 = st.columns(3)
    chart_specs = [
        (m1, "RMSE", "Root Mean Squared Error (Lower is Better)", "₹", ",.0f", None),
        (m2, "MAE", "Mean Absolute Error (Lower is Better)", "₹", ",.0f", None),
        (m3, "R2", "R² Score (Higher is Better)", "", ".4f", [0.85, 1.01]),
    ]

    for col, metric, title, prefix, fmt, y_range in chart_specs:
        with col:
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=comparison_df["Model"],
                        y=comparison_df[metric],
                        marker_color=colors,
                        text=comparison_df[metric],
                        texttemplate=f"{prefix}%{{text:{fmt}}}",
                        textposition="outside",
                        hovertemplate=f"<b>%{{x}}</b><br>{metric}: {prefix}%{{y:{fmt}}}<extra></extra>",
                    )
                ]
            )
            fig.update_layout(
                title={"text": title, "font": {"size": 14}},
                height=360,
                margin={"l": 15, "r": 15, "t": 50, "b": 30},
                yaxis_tickprefix=prefix,
                yaxis_range=y_range,
                xaxis_tickangle=-15,
            )
            st.plotly_chart(fig, width="stretch")

    st.markdown("### Error Diagnostics (Best Model: XGBoost)")
    d1, d2 = st.columns(2)
    with d1:
        st.image(
            str(PLOTS_DIR / "predicted_vs_actual.png"),
            caption="Predicted vs. Actual Ticket Price (5,000-row test sample)",
            width="stretch",
        )
        st.markdown(
            "- Points cluster tightly along the ideal `y = x` diagonal across both Economy and Business price bands (`R² = 0.9848`).\n"
            "- Moderate scatter widens mainly in high-fare Business tickets (>₹60,000), where dynamic carrier pricing varies most."
        )
    with d2:
        st.image(
            str(PLOTS_DIR / "residuals.png"),
            caption="Residual Error Distribution (Actual - Predicted, n=5,000)",
            width="stretch",
        )
        st.markdown(
            "- Errors are sharply centered around zero (`Mean: -62.9 INR`), showing virtually no systematic bias.\n"
            "- Most predictions fall closely within the ±₹1,509 MAE band, with a narrow peak and symmetric tails."
        )


def render_tab_insights() -> None:
    """Tab 3: Feature Importance & EDA Insights."""
    st.subheader("Top Airfare Drivers (XGBoost Feature Importance)")

    fi_col, desc_col = st.columns([3, 2])
    with fi_col:
        st.image(
            str(PLOTS_DIR / "feature_importance.png"),
            caption="Top 15 Normalized Feature Importances from XGBoost",
            width="stretch",
        )
    with desc_col:
        with st.container(border=True):
            st.markdown("#### Key Pricing Drivers")
            st.markdown(
                """
                - **Cabin Class (`81.6%`):** The single strongest determinant of fare—Business tickets average **₹52,540** vs. **₹6,572** for Economy (`7.99x` higher).
                - **Airline Tier (`Air India: 1.9%`):** Full-service carriers (`Vistara`, `Air India`) command higher fares and exclusively operate Business cabins in this dataset.
                - **Flight Duration (`1.8%`) & Stops (`0.8%`):** Longer itineraries and connecting flights introduce distinct cost tiers.
                - **Route & Time Slots:** Origin/destination hubs (`Delhi`, `Mumbai`, `Hyderabad`, `Kolkata`) and arrival windows capture corridor demand and schedule convenience.
                - **Booking Window (`days_left`):** Drives sharp non-linear surges during the final 2–3 weeks before departure.
                """
            )

    st.markdown("### Exploratory Data Analysis (300,153 Flights)")
    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.image(
            str(PLOTS_DIR / "price_distribution.png"),
            caption="Ticket Price Distribution by Cabin Class",
            width="stretch",
        )
        st.markdown(
            "- Strongly bimodal distribution separating **Economy** (median under ₹7,500) from **Business** (centered around ₹50,000–₹60,000).\n"
            "- Minimal overlap between the two cabin distributions explains why `class` dominates model splits."
        )
    with row1_c2:
        st.image(
            str(PLOTS_DIR / "price_by_airline.png"),
            caption="Ticket Price Across Airlines by Cabin Class",
            width="stretch",
        )
        st.markdown(
            "- Only **Vistara** and **Air India** offer Business class seats, driving their high overall average fares.\n"
            "- Within Economy, low-cost carriers (**AirAsia**, **Indigo**, **GO_FIRST**, **SpiceJet**) maintain tighter, lower medians."
        )

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.image(
            str(PLOTS_DIR / "price_vs_days_left.png"),
            caption="Average Ticket Price vs. Days Left Before Departure",
            width="stretch",
        )
        st.markdown(
            "- Average fares stay relatively flat when booking **20–49 days** ahead.\n"
            "- Sharp price escalation begins inside the **final 15–18 days**, peaking at 1 day before departure."
        )
    with row2_c2:
        st.image(
            str(PLOTS_DIR / "price_by_stops.png"),
            caption="Average Ticket Price by Number of Stops",
            width="stretch",
        )
        st.markdown(
            "- **1-stop** flights (`83.6%` of dataset) average **₹22,901**, significantly higher than **non-stop** flights (**₹9,376**).\n"
            "- **2+ stop** itineraries average **₹14,113**, largely driven by Economy-heavy multi-leg routing."
        )


def main() -> None:
    inject_custom_css()
    model = load_model()
    comparison_df = load_comparison_data()

    render_hero(comparison_df)

    best_mae = float(comparison_df.sort_values("RMSE", ascending=True).iloc[0]["MAE"])
    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Live Fare Estimator",
            "📊 Model Comparison & Evaluation",
            "🔍 Feature Importance & Insights",
        ]
    )

    with tab1:
        render_tab_estimator(model, mae_error=best_mae)
    with tab2:
        render_tab_comparison(comparison_df)
    with tab3:
        render_tab_insights()


if __name__ == "__main__":
    main()
