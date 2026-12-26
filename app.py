
"""Streamlit interface for the PyTorch ECG beat classifier.

Run with: streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from model import CLASSES, build_model, load_signals


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_model.pth"

# Select device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Streamlit page configuration
st.set_page_config(
    page_title="Heart Health Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("Heart Health Prediction")

st.caption(
    "Educational student project only — this tool is not a medical device "
    "and must not be used to diagnose, rule out, or treat a heart condition."
)


@st.cache_resource
def get_model(model_path):
    """Load and cache the trained PyTorch model."""

    model = build_model()

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


def predict_ecg(model, X):
    """Generate ECG predictions using PyTorch."""

    # Convert NumPy array into a PyTorch tensor
    signals = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)

    # Disable gradient calculation during prediction
    model.eval()

    with torch.inference_mode():

        # Get raw model outputs
        logits = model(signals)

        # Convert logits into class probabilities
        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities.cpu().numpy()


# Device information
st.caption(f"Running inference on: {DEVICE.type.upper()}")


# ECG file upload
uploaded_file = st.file_uploader(
    "Upload ECG beats as a CSV file",
    type=["csv"],
    help=(
        "Use a header-less CSV with 187 scaled ECG values "
        "in each row. The optional label column is ignored "
        "for prediction."
    ),
)


if uploaded_file is not None:

    # Load and validate ECG data
    try:

        X, _ = load_signals(uploaded_file)

    except ValueError as exc:

        st.error(str(exc))
        st.stop()

    # Check whether trained model exists
    if not MODEL_PATH.exists():

        st.error(
            "The trained model file 'heart_model.pth' was not found. "
            "Run train.py first to create it."
        )

        st.stop()

    # Load model and generate predictions
    try:

        model = get_model(str(MODEL_PATH))

        probabilities = predict_ecg(
            model,
            X
        )

    except Exception as exc:

        st.error(
            f"Could not load the model or generate predictions: {exc}"
        )

        st.stop()

    # Validate prediction output
    if (
        probabilities.ndim != 2
        or probabilities.shape != (len(X), len(CLASSES))
        or not np.isfinite(probabilities).all()
    ):

        st.error(
            "The model returned an unexpected or invalid prediction output."
        )

        st.stop()

    # Get predicted classes
    predictions = probabilities.argmax(axis=1)

    # Prepare prediction results
    result = pd.DataFrame({

        "Beat": range(1, len(X) + 1),

        "Prediction": [
            CLASSES[index] for index in predictions
        ],

        "Top class probability": probabilities.max(
            axis=1
        ).round(3),

    })

    # Calculate class counts
    flagged_count = int(
        (predictions != 0).sum()
    )

    normal_count = len(predictions) - flagged_count

    # Display summary metrics
    st.subheader("ECG Analysis Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Beats analyzed",
        len(X)
    )

    col2.metric(
        "Classified as Normal",
        normal_count
    )

    col3.metric(
        "Classified as other classes",
        flagged_count
    )

    # Display classification message
    if flagged_count:

        st.warning(
            f"The model classified {flagged_count} of {len(X)} beats "
            "as something other than Normal. This is not a diagnosis."
        )

    else:

        st.info(
            f"The model classified all {len(X)} beats as Normal. "
            "This does not rule out a heart condition."
        )

    st.caption(
        "Top class probability is the model's largest softmax output. "
        "It is not a calibrated measure of clinical certainty."
    )

    # Beat-by-beat prediction table
    st.subheader("Beat-by-beat predictions")

    st.dataframe(
        result,
        hide_index=True,
        use_container_width=True
    )

    # Visualizations
    left, right = st.columns(2)

    with left:

        st.subheader("Predicted class distribution")

        counts = (
            result["Prediction"]
            .value_counts()
            .reindex(CLASSES, fill_value=0)
        )

        st.bar_chart(counts)

    with right:

        st.subheader("Inspect an ECG beat")

        beat_number = st.number_input(
            "Select beat number",
            min_value=1,
            max_value=len(X),
            value=1,
            step=1,
        )

        selected_index = int(beat_number) - 1

        st.write(
            f"Prediction: **{result.loc[selected_index, 'Prediction']}**"
        )

        st.line_chart(
            X[selected_index, :, 0]
        )

    # Download prediction results
    csv_data = result.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download prediction results",
        data=csv_data,
        file_name="ecg_prediction_results.csv",
        mime="text/csv",
    )

    # Medical disclaimer
    st.warning(
        "If you have symptoms or concerns about your heart, seek advice "
        "from a qualified healthcare professional regardless of this result."
    )
