
"""Train and evaluate the ECG CNN + BiLSTM classifier using PyTorch.

Expected input files:
- mitbih_train.csv
- mitbih_test.csv

Both files must be header-less CSVs with 187 signal values
and one integer label column (188 columns total).
"""

import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from model import CLASSES, build_model, load_signals


# Configuration
RANDOM_STATE = 42
MODEL_PATH = "heart_model.pth"

EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 4


def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loss(model, loader, criterion, device):
    """Calculate validation loss."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for signals, labels in loader:

            signals = signals.to(device)
            labels = labels.to(device)

            outputs = model(signals)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * signals.size(0)
            total_samples += signals.size(0)

    return total_loss / total_samples


def predict(model, X, device):
    """Generate predictions for ECG signals."""

    model.eval()

    predictions = []

    # Process predictions in batches
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    with torch.no_grad():

        for (signals,) in loader:

            signals = signals.to(device)

            outputs = model(signals)

            batch_predictions = torch.argmax(
                outputs, dim=1
            )

            predictions.extend(
                batch_predictions.cpu().numpy()
            )

    return np.array(predictions)


def main():

    set_seed(RANDOM_STATE)

    # Select available device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 55)
    print("HEART HEALTH MONITOR - PyTorch CNN + BiLSTM")
    print("=" * 55)

    print("\nUsing device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load training and testing datasets
    print("\nLoading ECG datasets...")

    X, y = load_signals("mitbih_train.csv")
    X_test, y_test = load_signals("mitbih_test.csv")

    if y is None or y_test is None:
        raise ValueError(
            "Both training and testing CSV files must include "
            "labels in column 188."
        )

    if len(X) == 0 or len(X_test) == 0:
        raise ValueError(
            "Training and testing datasets cannot be empty."
        )

    print("Training samples:", len(X))
    print("Testing samples:", len(X_test))

    # Check class distribution
    labels, counts = np.unique(y, return_counts=True)

    if np.min(counts) < 2:
        raise ValueError(
            "Each class in the training data needs at least "
            "two records for a stratified split."
        )

    # Train-validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X,
        y,
        test_size=0.1,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\nTraining samples:", len(X_tr))
    print("Validation samples:", len(X_val))

    # Calculate class weights
    train_labels = np.unique(y_tr)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=train_labels,
        y=y_tr,
    )

    # Square-root weighting reduces the strength
    # of class rebalancing.
    class_weights = np.sqrt(class_weights)

    # Create a weight for every output class
    weight_array = np.ones(
        len(CLASSES),
        dtype=np.float32
    )

    for label, weight in zip(
        train_labels, class_weights
    ):
        weight_array[label] = weight

    weight_tensor = torch.tensor(
        weight_array,
        dtype=torch.float32
    ).to(device)

    # Convert NumPy arrays into PyTorch tensors
    X_tr_tensor = torch.tensor(
        X_tr,
        dtype=torch.float32
    )

    y_tr_tensor = torch.tensor(
        y_tr,
        dtype=torch.long
    )

    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.float32
    )

    y_val_tensor = torch.tensor(
        y_val,
        dtype=torch.long
    )

    # Create datasets
    train_dataset = TensorDataset(
        X_tr_tensor,
        y_tr_tensor
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        y_val_tensor
    )

    # Create data loaders
    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Build CNN + BiLSTM model
    print("\nBuilding PyTorch CNN + BiLSTM model...")

    model = build_model().to(device)

    # Loss function
    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor
    )

    # Adam optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    print("\nStarting model training...")
    print("=" * 55)

    best_val_loss = float("inf")
    best_model_weights = None
    patience_counter = 0

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        total_samples = 0
        correct_predictions = 0

        for signals, labels_batch in train_loader:

            signals = signals.to(device)
            labels_batch = labels_batch.to(device)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(signals)

            # Calculate loss
            loss = criterion(
                outputs,
                labels_batch
            )

            # Backpropagation
            loss.backward()

            # Update model parameters
            optimizer.step()

            # Track training loss
            running_loss += (
                loss.item() * signals.size(0)
            )

            total_samples += signals.size(0)

            # Calculate training accuracy
            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct_predictions += (
                predictions == labels_batch
            ).sum().item()

        train_loss = running_loss / total_samples

        train_accuracy = (
            correct_predictions / total_samples
        )

        # Validation
        val_loss = evaluate_loss(
            model,
            val_loader,
            criterion,
            device
        )

        # Adjust learning rate
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Accuracy: {train_accuracy:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| LR: {current_lr:.6f}"
        )

        # Save best model weights in memory
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_model_weights = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print(
                "\nEarly stopping triggered. "
                "Validation loss did not improve."
            )

            break

    # Restore best model weights
    if best_model_weights is not None:

        model.load_state_dict(best_model_weights)

    # Save trained model
    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

    print("\n" + "=" * 55)
    print("MODEL TRAINING COMPLETED")
    print("=" * 55)

    print(f"Saved trained model to: {MODEL_PATH}")

    # Evaluate on independent test dataset
    print("\nEvaluating model on test dataset...")

    predictions = predict(
        model,
        X_test,
        device
    )

    class_ids = list(range(len(CLASSES)))

    test_accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    print(
        "\nTest accuracy:",
        round(test_accuracy, 4)
    )

    print(
        "Macro F1-score:",
        round(macro_f1, 4)
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=class_ids,
            target_names=CLASSES,
            digits=3,
            zero_division=0,
        )
    )

    print("Confusion matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=class_ids
        )
    )

    # Generate sample patient ECG signals
    rng = np.random.default_rng(RANDOM_STATE)

    sample_count = min(20, len(X_test))

    sample_indices = rng.choice(
        len(X_test),
        sample_count,
        replace=False
    )

    sample = pd.DataFrame(
        X_test[sample_indices, :, 0]
    )

    sample.to_csv(
        "sample_patient.csv",
        header=False,
        index=False
    )

    print(
        "\nCreated sample_patient.csv "
        "for testing the Streamlit app."
    )

    print("\nTraining and evaluation completed successfully!")


if __name__ == "__main__":
    main()
