from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import StrMethodFormatter


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

MODEL_FILE = OUTPUTS / "forest_fire_model.joblib"
METRICS_FILE = OUTPUTS / "metrics.csv"
PREDICTIONS_FILE = OUTPUTS / "test_predictions.csv"
DISTRIBUTION_FILE = OUTPUTS / "area_distribution.png"

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DAYS = "mon tue wed thu fri sat sun".split()

WEATHER_LABELS = {
    "temp": "Temperature (°C)",
    "RH": "Relative humidity (%)",
    "wind": "Wind speed (km/h)",
    "rain": "Rain (mm/m²)",
}

INDEX_LABELS = {
    "FFMC": "Fine Fuel Moisture Code (FFMC)",
    "DMC": "Duff Moisture Code (DMC)",
    "DC": "Drought Code (DC)",
    "ISI": "Initial Spread Index (ISI)",
}


st.set_page_config(
    page_title="Forest Fire Area Explorer",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1200px;
        padding-top: 2.3rem;
        padding-bottom: 3rem;
    }
    .project-hero {
        background: linear-gradient(112deg, #1b252e 15%, #26231f 72%, #422a1d);
        border: 1px solid #53606d;
        border-left: 5px solid #ffc17a;
        border-radius: 18px;
        padding: clamp(1.4rem, 4vw, 2.8rem);
        margin-bottom: 1.2rem;
    }
    .project-hero h1 {
        color: #ffffff;
        font-size: clamp(2rem, 4.5vw, 3.4rem);
        line-height: 1.12;
        margin: 0 0 0.65rem;
        padding: 0;
    }
    .project-hero p {
        color: #e3eaf2;
        line-height: 1.6;
        max-width: 44rem;
        margin: 0 0 0.65rem;
    }
    .project-hero .project-source {
        color: #ffce99;
        font-weight: 600;
        margin-bottom: 0;
    }
    [role="tablist"] {
        gap: 0.35rem;
        overflow-x: auto;
    }
    [role="tab"] {
        flex-shrink: 0;
        padding-inline: 1rem;
        border-radius: 8px 8px 0 0;
        white-space: nowrap;
    }
    [role="tab"] p {
        font-weight: 600;
    }
    [role="tab"][aria-selected="true"] {
        background: color-mix(in srgb, currentColor 9%, transparent);
    }
    [role="tab"][aria-selected="true"] p {
        font-weight: 800;
    }
    [role="tabpanel"] {
        padding-top: 1rem;
    }
    [data-testid="stMetric"] {
        border: 1px solid color-mix(in srgb, currentColor 30%, transparent);
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stForm"] {
        border-radius: 14px;
        padding: 1.1rem;
    }
    button:focus-visible, a:focus-visible {
        outline: 2px solid currentColor;
        outline-offset: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_csv(path, modified_ns):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path, modified_ns):
    # Load the model created by this project's local training script.
    return joblib.load(path)


def hectares(value):
    return f"{float(value):,.2f} ha"


def choose_record(examples, key):
    return st.selectbox(
        "Choose a historical fire record",
        options=examples.index.tolist(),
        format_func=lambda record_id: f"Fire record {record_id}",
        key=key,
    )


def render_header():
    st.markdown(
        """
        <div class="project-hero">
            <h1>Forest Fire Area Explorer</h1>
            <p>
                Estimate burned area from weather and fire conditions.
                Explore a historical fire or upload a CSV to process multiple records.
            </p>
            <p class="project-source">
                UCI Forest Fires dataset · Northeastern Portugal
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def overview_page(examples):
    st.header("Explore a historical fire")
    st.write(
        "Choose a record held out during training and compare the model’s "
        "estimate with the recorded burned area."
    )

    record_id = choose_record(examples, "overview_record")
    example = examples.loc[record_id]

    predicted, actual, error = st.columns(3)
    predicted.metric("Predicted burned area", hectares(example["predicted_area_ha"]))
    actual.metric("Recorded burned area", hectares(example["actual_area_ha"]))
    error.metric("Absolute error", hectares(example["absolute_error_ha"]))

    st.subheader("Conditions for this fire")
    weather_column, index_column = st.columns(2, gap="large")

    with weather_column:
        st.markdown("**Weather and location**")
        weather = {
            label: f"{float(example[field]):g}"
            for field, label in WEATHER_LABELS.items()
        }
        weather["Map grid"] = f"X {int(example['X'])}, Y {int(example['Y'])}"
        weather["Calendar"] = f"{example['day'].title()}, {example['month'].title()}"
        st.dataframe(
            pd.DataFrame(weather.items(), columns=["Measurement", "Value"]),
            hide_index=True,
        )

    with index_column:
        st.markdown("**Fire-weather indices**")
        indices = [
            (label, float(example[field]))
            for field, label in INDEX_LABELS.items()
        ]
        st.dataframe(
            pd.DataFrame(indices, columns=["Index", "Value"]),
            hide_index=True,
        )


def single_prediction_page(examples, model):
    st.subheader("Estimate one fire")
    st.write(
        "Choose a historical example to fill the form, then edit the conditions "
        "and submit to calculate an estimate."
    )

    record_id = choose_record(examples, "prediction_record")
    example = examples.loc[record_id]
    form_column, result_column = st.columns([1.8, 1], gap="large")

    with form_column:
        with st.form(f"single_fire_form_{record_id}"):
            location_column, weather_column = st.columns(2)

            with location_column:
                st.markdown("**Location and calendar**")
                grid_x = st.number_input("Map grid X", 1, 9, int(example["X"]))
                grid_y = st.number_input("Map grid Y", 2, 9, int(example["Y"]))
                month = st.selectbox(
                    "Month", MONTHS, index=MONTHS.index(example["month"])
                )
                day = st.selectbox(
                    "Day of week", DAYS, index=DAYS.index(example["day"])
                )

            with weather_column:
                st.markdown("**Weather conditions**")
                temperature = st.number_input(
                    WEATHER_LABELS["temp"],
                    value=float(example["temp"]),
                    step=0.1,
                )
                humidity = st.number_input(
                    WEATHER_LABELS["RH"],
                    min_value=0.0,
                    max_value=100.0,
                    value=float(example["RH"]),
                    step=1.0,
                )
                wind = st.number_input(
                    WEATHER_LABELS["wind"],
                    min_value=0.0,
                    value=float(example["wind"]),
                    step=0.1,
                )
                rain = st.number_input(
                    WEATHER_LABELS["rain"],
                    min_value=0.0,
                    value=float(example["rain"]),
                    step=0.1,
                )

            st.markdown("**Fire-weather indices**")
            index_columns = st.columns(2)
            indices = {}

            for position, (field, label) in enumerate(INDEX_LABELS.items()):
                with index_columns[position % 2]:
                    indices[field] = st.number_input(
                        label,
                        min_value=0.0,
                        value=float(example[field]),
                        step=0.1,
                    )

            submitted = st.form_submit_button(
                "Estimate burned area",
                type="primary",
            )

    if submitted:
        inputs = {
            "X": grid_x,
            "Y": grid_y,
            "month": month,
            "day": day,
            "temp": temperature,
            "RH": humidity,
            "wind": wind,
            "rain": rain,
            **indices,
        }
        model_input = pd.DataFrame([inputs], columns=model.feature_names_in_)
        area = float(model.predict(model_input)[0])
        st.session_state["single_fire_estimate"] = {
            "record_id": record_id,
            "area": area,
        }

    with result_column:
        st.subheader("Prediction result")
        estimate = st.session_state.get("single_fire_estimate")

        if estimate is not None and estimate["record_id"] == record_id:
            st.metric("Estimated burned area", hectares(estimate["area"]))
            st.caption("Last submitted estimate · 1 hectare = 10,000 m²")
        else:
            st.write("Submit the form to calculate the estimated area in hectares.")


def validate_batch(rows, required):
    features = rows.loc[:, required].copy()
    errors = {}

    for column in required:
        if column in ("month", "day"):
            values = features[column].astype("string").str.strip().str.lower()
            allowed = MONTHS if column == "month" else DAYS
            invalid = ~values.isin(allowed)
        else:
            values = pd.to_numeric(features[column], errors="coerce")
            invalid = values.isna() | values.isin([float("inf"), float("-inf")])

            if column == "X":
                invalid |= ~values.between(1, 9) | values.mod(1).ne(0)
            elif column == "Y":
                invalid |= ~values.between(2, 9) | values.mod(1).ne(0)
            elif column == "RH":
                invalid |= ~values.between(0, 100)
            elif column in ("wind", "rain", *INDEX_LABELS):
                invalid |= values.lt(0)

        if invalid.any():
            # Record 1 is the first data row after the CSV header.
            record_numbers = features.index[invalid][:5] + 1
            errors[column] = ", ".join(str(number) for number in record_numbers)

        features[column] = values

    return features, errors


def batch_prediction_page(examples, model):
    st.subheader("Estimate multiple fires")
    st.write(
        "Download the example CSV, replace the sample rows with your fire "
        "conditions, and upload the completed file."
    )

    required = model.feature_names_in_.tolist()
    template = examples.loc[:, required].head(3)

    st.download_button(
        "Download example CSV",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="fire_input_examples.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload fire conditions",
        type=["csv"],
        key="batch_fire_conditions",
    )

    if uploaded is None:
        return

    try:
        rows = pd.read_csv(uploaded, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("This file could not be read. Save it as a UTF-8 CSV and try again.")
        return

    rows.columns = rows.columns.str.strip()

    if rows.columns.duplicated().any():
        st.error("The CSV contains repeated column names.")
        return

    missing = [column for column in required if column not in rows.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    if rows.empty:
        st.error("The CSV contains a header but no fire records.")
        return

    features, errors = validate_batch(rows, required)

    if errors:
        st.error("Correct the flagged values and upload the CSV again.")
        st.dataframe(
            pd.DataFrame(
                errors.items(),
                columns=["Column", "First affected record numbers"],
            ),
            hide_index=True,
        )
        st.caption(
            "Record 1 is the first row after the header. Use three-letter "
            "month and day names, whole-number map grid values, and humidity "
            "between 0 and 100."
        )
        return

    output = rows.copy()
    output["predicted_area_ha"] = model.predict(features).round(2)

    st.success(f"Generated estimates for {len(output):,} fire records.")
    st.dataframe(output, hide_index=True)

    st.download_button(
        "Download estimated burned areas",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="predicted_burned_areas.csv",
        mime="text/csv",
    )


def evaluation_chart(examples):
    actual = examples["actual_area_ha"]
    predicted = examples["predicted_area_ha"]
    limit = max(float(actual.max()), float(predicted.max()), 1.0) * 1.15

    panel = "#1C232D"
    text = "#F5F7FA"
    muted = "#D1DAE5"

    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=panel)
    ax.set_facecolor(panel)

    ax.scatter(
        actual,
        predicted,
        color="#FFC17A",
        alpha=0.8,
        s=35,
        linewidths=0,
        label="Held-out fire",
    )
    ax.plot(
        [0, limit],
        [0, limit],
        color="#B4DEC7",
        linestyle="--",
        linewidth=1.4,
        label="Predicted equals recorded",
    )

    # A linear region near zero keeps zero-area records visible.
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Recorded burned area (ha)", color=text, labelpad=10)
    ax.set_ylabel("Predicted burned area (ha)", color=text, labelpad=10)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.tick_params(colors=muted)
    ax.grid(color="#394552", linewidth=0.7)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("#657487")

    ax.legend(facecolor=panel, edgecolor="#657487", labelcolor=text)
    fig.tight_layout(pad=1.5)
    return fig


def evaluation_page(examples, metrics):
    st.header("Model Evaluation")
    st.write(
        f"The Random Forest and median baseline were evaluated on the same "
        f"**{len(examples)} held-out fire records**."
    )

    scores = metrics.set_index("model")
    forest_mae = float(scores.loc["Random Forest", "mae_ha"])
    baseline_mae = float(scores.loc["Median baseline", "mae_ha"])
    difference = baseline_mae - forest_mae

    first, second = st.columns(2)
    first.metric("Random Forest MAE", hectares(forest_mae))
    second.metric("Median baseline MAE", hectares(baseline_mae))

    if abs(difference) < 0.005:
        st.write("The two methods have the same MAE to two decimal places.")
    elif difference > 0:
        st.write(
            f"The Random Forest reduced MAE by **{hectares(difference)}** "
            "on this split."
        )
    else:
        st.write(
            f"The median baseline achieved an MAE **{hectares(-difference)} lower** "
            "on this split."
        )

    chart_column, table_column = st.columns([1.5, 1], gap="large")

    with chart_column:
        st.subheader("Recorded vs. predicted area")
        fig = evaluation_chart(examples)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "The dashed line marks a perfect prediction. "
            "The axes compress large values so smaller fires remain visible."
        )

    with table_column:
        st.subheader("Error comparison")
        display = metrics.rename(
            columns={
                "model": "Model",
                "mae_ha": "MAE (ha)",
                "rmse_ha": "RMSE (ha)",
            }
        )
        st.dataframe(display.round(2), hide_index=True)
        st.write(
            "**MAE** is the average absolute error. "
            "**RMSE** gives larger errors more weight."
        )
        st.download_button(
            "Download held-out predictions",
            data=PREDICTIONS_FILE.read_bytes(),
            file_name="forest_fire_test_predictions.csv",
            mime="text/csv",
        )

    with st.expander("Inspect the 10 largest prediction errors"):
        largest = (
            examples.nlargest(10, "absolute_error_ha")[
                ["actual_area_ha", "predicted_area_ha", "absolute_error_ha"]
            ]
            .reset_index()
            .rename(
                columns={
                    "row_id": "Fire record",
                    "actual_area_ha": "Recorded area (ha)",
                    "predicted_area_ha": "Predicted area (ha)",
                    "absolute_error_ha": "Absolute error (ha)",
                }
            )
        )
        st.dataframe(largest.round(2), hide_index=True)


def methodology_page():
    st.header("Methodology")

    st.subheader("Dataset")
    st.write(
        "The UCI Forest Fires dataset contains 517 historical records from "
        "northeastern Portugal. The target is the recorded burned area in hectares."
    )
    st.markdown(
        "[View the UCI Forest Fires dataset]"
        "(https://archive.ics.uci.edu/dataset/162/forest+fires)"
    )

    if DISTRIBUTION_FILE.is_file():
        with st.expander("View the burned-area distribution"):
            st.image(
                str(DISTRIBUTION_FILE),
                caption="Original and log-transformed burned areas.",
            )

    st.subheader("Training and evaluation")
    st.markdown(
        """
1. **Split the dataset.** Hold out 20% of the records for evaluation.
2. **Prepare features.** One-hot encode month and day and retain the numeric measurements.
3. **Fit the Random Forest.** Train it on `log1p(area)` to compress the target range.
4. **Convert the predictions.** Use `expm1` to return estimates in hectares.
5. **Compare models.** Evaluate the Random Forest and median baseline using MAE and RMSE.
        """
    )

    st.subheader("Scope")
    st.write(
        "This dashboard supports historical analysis and burned-area estimation "
        "using the dataset’s input schema. The model was evaluated on one split "
        "from one study region. Large fires and conditions from other regions "
        "may produce larger errors."
    )


def main():
    render_header()

    required_files = (MODEL_FILE, METRICS_FILE, PREDICTIONS_FILE)
    missing = [path.name for path in required_files if not path.is_file()]

    if missing:
        st.error("Run train.py to generate the dashboard files.")
        st.write("Missing from outputs/: " + ", ".join(missing))
        st.stop()

    examples = read_csv(
        PREDICTIONS_FILE, PREDICTIONS_FILE.stat().st_mtime_ns
    ).set_index("row_id")
    metrics = read_csv(METRICS_FILE, METRICS_FILE.stat().st_mtime_ns)
    model = load_model(MODEL_FILE, MODEL_FILE.stat().st_mtime_ns)

    overview, predict, evaluation, methodology = st.tabs([
        "Overview",
        "Predict Burned Area",
        "Model Evaluation",
        "Methodology",
    ])

    with overview:
        overview_page(examples)

    with predict:
        mode = st.radio(
            "Prediction mode",
            ["Single estimate", "Batch upload"],
            horizontal=True,
        )
        if mode == "Single estimate":
            single_prediction_page(examples, model)
        else:
            batch_prediction_page(examples, model)

    with evaluation:
        evaluation_page(examples, metrics)

    with methodology:
        methodology_page()


if __name__ == "__main__":
    main()