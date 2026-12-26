
"""PyTorch CNN + BiLSTM model and ECG data loading utilities."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


SIGNAL_LEN = 187

CLASSES = [
    "Normal",
    "Supraventricular",
    "Ventricular",
    "Fusion",
    "Unclassified",
]


class CNNBiLSTMClassifier(nn.Module):
    """CNN + BiLSTM ECG heartbeat classifier."""

    def __init__(self):
        super().__init__()

        # First CNN block
        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=64,
            kernel_size=5,
            padding=2
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Second CNN block
        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=5,
            padding=2
        )
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        self.relu = nn.ReLU()

        # First Bidirectional LSTM
        self.lstm1 = nn.LSTM(
            input_size=128,
            hidden_size=64,
            batch_first=True,
            bidirectional=True
        )

        # Second Bidirectional LSTM
        self.lstm2 = nn.LSTM(
            input_size=128,
            hidden_size=32,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected layers
        self.fc1 = nn.Linear(64, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, len(CLASSES))

    def forward(self, x):

        # Validate input dimensions
        if x.ndim != 3:
            raise ValueError(
                "Expected ECG input with 3 dimensions."
            )

        # Convert (batch, 187, 1) to (batch, 1, 187)
        if x.shape[-1] == 1:
            x = x.transpose(1, 2)

        if x.shape[1] != 1 or x.shape[2] != SIGNAL_LEN:
            raise ValueError(
                f"Expected input shape (batch, 1, {SIGNAL_LEN})."
            )

        # CNN feature extraction
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        # Convert to LSTM format
        # (batch, channels, sequence) -> (batch, sequence, channels)
        x = x.transpose(1, 2)

        # First BiLSTM
        x, _ = self.lstm1(x)

        # Second BiLSTM
        _, (hidden, _) = self.lstm2(x)

        # Combine final forward and backward hidden states
        x = torch.cat((hidden[0], hidden[1]), dim=1)

        # Classification
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        # Return raw logits for CrossEntropyLoss
        return x


def build_model():
    """Build the PyTorch CNN + BiLSTM classifier."""
    return CNNBiLSTMClassifier()


def load_signals(source):
    """
    Read a header-less CSV containing 187 ECG values per row.
    An optional 188th column contains the integer class label.
    """

    try:
        df = pd.read_csv(source, header=None)

    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty.") from exc

    except pd.errors.ParserError as exc:
        raise ValueError(
            "The CSV file could not be parsed."
        ) from exc

    if df.empty:
        raise ValueError("The CSV contains no ECG records.")

    if df.shape[1] not in (SIGNAL_LEN, SIGNAL_LEN + 1):
        raise ValueError(
            f"Expected 187 or 188 columns, but found {df.shape[1]}."
        )

    try:
        data = df.to_numpy(dtype=np.float32)

    except (ValueError, TypeError) as exc:
        raise ValueError(
            "The CSV must contain numeric values only."
        ) from exc

    X = data[:, :SIGNAL_LEN]

    if not np.isfinite(X).all():
        raise ValueError(
            "ECG values contain empty, infinite, or invalid values."
        )

    if X.min() < 0 or X.max() > 1:
        raise ValueError(
            "ECG signal values must be scaled between 0 and 1."
        )

    y = None

    if df.shape[1] == SIGNAL_LEN + 1:

        raw_labels = data[:, SIGNAL_LEN]

        if not np.isfinite(raw_labels).all():
            raise ValueError(
                "Labels contain empty or invalid values."
            )

        if not np.equal(
            raw_labels, np.floor(raw_labels)
        ).all():
            raise ValueError("Labels must be whole numbers.")

        y = raw_labels.astype(np.int64)

        if not np.isin(
            y, np.arange(len(CLASSES))
        ).all():
            raise ValueError(
                f"Labels must be integers from 0 to {len(CLASSES) - 1}."
            )

    return X[..., np.newaxis], y
