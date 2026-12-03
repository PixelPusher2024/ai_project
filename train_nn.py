import argparse
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
SEED = 42
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
MAX_EPOCHS = 80
PATIENCE = 12
DEFAULT_THRESHOLD = 0.5

def split_real_data():
    """Splits data into Train, Validation, Threshold-Val, and Test."""
    real = pd.read_csv(ROOT / "data/Telco-Customer-Churn.csv").drop(columns="customerID")
    real["TotalCharges"] = pd.to_numeric(real["TotalCharges"], errors="coerce").fillna(0)
    
    # 60% Train, 40% Temp
    train, temp = train_test_split(real, test_size=0.40, stratify=real["Churn"], random_state=SEED)
    
    # Split Temp into 20% Val (for early stopping), 10% Threshold-Val, 10% Test
    val, temp2 = train_test_split(temp, test_size=0.50, stratify=temp["Churn"], random_state=SEED)
    threshold_val, test = train_test_split(temp2, test_size=0.50, stratify=temp2["Churn"], random_state=SEED)
    
    return train, val, threshold_val, test

def make_preprocessor(train):
    categorical = train.columns.drop([*NUMERIC_COLUMNS, "Churn"]).tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLUMNS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ]).fit(train.drop(columns="Churn"))

def to_tensors(frame, preprocessor):
    features = preprocessor.transform(frame.drop(columns="Churn")).astype(np.float32)
    labels = frame["Churn"].map({"Yes": 1, "No": 0}).to_numpy(dtype=np.float32)
    return torch.from_numpy(features), torch.from_numpy(labels)

class ChurnNet(nn.Sequential):
    def __init__(self, input_size):
        super().__init__(nn.Linear(input_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, features):
        return super().forward(features).squeeze(-1)

def fit_network(training, validation):
    torch.manual_seed(SEED)
    model = ChurnNet(training[0].shape[1])
    loader = DataLoader(
        TensorDataset(*training), batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    
    # Calculate positive weight to handle imbalance natively
    labels = training[1]
    pos_weight = torch.tensor([(len(labels) - labels.sum()) / labels.sum()])
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    best_loss = float("inf")
    best_epoch = 0
    best_weights = deepcopy(model.state_dict())
    validation_features, validation_targets = validation

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_training_loss = 0.0
        for features, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_training_loss += loss.item() * labels.numel()

        training_loss = total_training_loss / len(loader.dataset)
        
        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_features)
            validation_loss = criterion(validation_logits, validation_targets).item()
            
        scheduler.step(validation_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | LR {current_lr:.6f} | Train loss {training_loss:.4f} | Val loss {validation_loss:.4f}", flush=True)
        
        if validation_loss < best_loss - 0.0001:
            best_loss = validation_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            print(f"Early stopping at epoch {epoch}. Restoring epoch {best_epoch}.", flush=True)
            break

    model.load_state_dict(best_weights)
    return model, best_epoch, epoch, best_loss

@torch.no_grad()
def predict_probabilities(model, features):
    model.eval()
    return torch.sigmoid(model(features)).numpy()

def select_threshold(labels, probabilities):
    thresholds = np.arange(15, 61) / 100
    scores = [f1_score(labels, probabilities >= t, zero_division=0) for t in thresholds]
    best = np.argmax(scores)
    return float(thresholds[best]), scores[best]

def metrics_from_counts(counts):
    tn, fp, fn, tp = counts.ravel()
    accuracy = (tp + tn) / counts.sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return accuracy, precision, recall, f1

def report(labels, probabilities, threshold, title="Test"):
    counts = confusion_matrix(labels, probabilities >= threshold, labels=[0, 1])
    tn, fp, fn, tp = counts.ravel()
    accuracy, precision, recall, f1 = metrics_from_counts(counts)
    print(f"\n--- {title} Results at threshold {threshold:.2f} ---")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a churn network.")
    parser.add_argument("--synthetic-rows", type=int, default=0, help="Generate synthetic data.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    train, val, threshold_val, test = split_real_data()
    print(f"Data split: {len(train)} train | {len(val)} val (early stop) | {len(threshold_val)} val (threshold) | {len(test)} test")
    
    preprocessor = make_preprocessor(train)
    
    candidates = [("real only", train)]
    if args.synthetic_rows:
        try:
            from generate_data import sample_synthetic
            synthetic = sample_synthetic(train, args.synthetic_rows)
            candidates.append(("real + synthetic", pd.concat([train, synthetic], ignore_index=True)))
        except ImportError:
            print("generate_data.py not found. Proceeding with real data only.")

    best_f1 = -1
    selected_model = None
    selected_threshold = DEFAULT_THRESHOLD
    selected_name = ""

    # 1. Baseline comparison
    print("\nTraining Baseline (Logistic Regression)...")
    X_train_flat = preprocessor.transform(train.drop(columns="Churn"))
    X_thresh_flat = preprocessor.transform(threshold_val.drop(columns="Churn"))
    y_train = train["Churn"].map({"Yes": 1, "No": 0})
    y_thresh = threshold_val["Churn"].map({"Yes": 1, "No": 0})
    
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED)
    lr.fit(X_train_flat, y_train)
    lr_probs = lr.predict_proba(X_thresh_flat)[:, 1]
    lr_threshold, lr_f1 = select_threshold(y_thresh, lr_probs)
    print(f"Baseline LR Validation F1: {lr_f1:.4f} (at threshold {lr_threshold:.2f})")

    # 2. Neural Network Evaluation
    for name, training_data in candidates:
        print(f"\nTraining {name} on {len(training_data):,} rows...")
        model, best_epoch, epochs_run, loss = fit_network(
            to_tensors(training_data, preprocessor), to_tensors(val, preprocessor)
        )
        
        # Select threshold on the dedicated threshold_val set
        thresh_feats, thresh_labels = to_tensors(threshold_val, preprocessor)
        val_probs = predict_probabilities(model, thresh_feats)
        threshold, score = select_threshold(thresh_labels.numpy(), val_probs)
        
        print(f"{name}: Best epoch {best_epoch}/{epochs_run} | Val Loss {loss:.4f} | Threshold F1 {score:.4f} (Threshold {threshold:.2f})")
        
        if score > best_f1:
            best_f1 = score
            selected_model = model
            selected_threshold = threshold
            selected_name = name

    print(f"\nSelected Model: {selected_name}")
    
    # 3. Final Test Evaluation
    test_features, test_labels = to_tensors(test, preprocessor)
    probabilities = predict_probabilities(selected_model, test_features)
    
    report(test_labels.numpy(), probabilities, selected_threshold, title="Final Test (Optimized Threshold)")
    
    if selected_threshold != DEFAULT_THRESHOLD:
        report(test_labels.numpy(), probabilities, DEFAULT_THRESHOLD, title="Final Test (Default Threshold)")

    # 4. Save artifacts
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    torch.save(selected_model.state_dict(), model_dir / "pytorch_nn.pth")
    joblib.dump(
        {"preprocessor": preprocessor, "threshold": selected_threshold, "input_size": test_features.shape[1]},
        model_dir / "pytorch_nn_inference.pkl",
    )
    print("\nSaved weights and inference settings in models/")

if __name__ == "__main__":
    main()