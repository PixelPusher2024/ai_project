"""Final training script — three principled fixes over Run 1.
Run: python train.py
"""
import json, warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH).drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
print(f"Shape: {df.shape}")

# K-Means segmentation
seg_scaler = StandardScaler()
seg_scaled = seg_scaler.fit_transform(df[["tenure", "MonthlyCharges", "TotalCharges"]])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Segment"] = kmeans.fit_predict(seg_scaled)

X = df.drop(columns=["Churn"]); y = df["Churn"]
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Segment"]
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# Preprocessor WITH Segment (used by DT + MLP)
prep_with_seg = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
])
# Preprocessor WITHOUT Segment (used by KNN to avoid double-counting)
numeric_no_seg = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_no_seg = [c for c in X.columns if c not in numeric_no_seg]
prep_no_seg = ColumnTransformer([
    ("num", StandardScaler(), numeric_no_seg),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_no_seg),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------------- KNN (no Segment feature, smaller k grid) ----------------
print("Training KNN ...")
knn_grid = GridSearchCV(
    Pipeline([("prep", prep_no_seg),
              ("clf", KNeighborsClassifier(weights="distance"))]),
    {"clf__n_neighbors": [7, 9, 11, 13]},
    cv=10, scoring="f1", n_jobs=-1,
).fit(X_train, y_train)
knn_model = knn_grid.best_estimator_
print("KNN best:", knn_grid.best_params_)

# ------------- Decision Tree (grid over class_weight) -------------
print("Training Decision Tree ...")
dt_grid = GridSearchCV(
    Pipeline([("prep", prep_with_seg),
              ("clf", DecisionTreeClassifier(random_state=42))]),
    {"clf__max_depth": [4, 6, 8, 10],
     "clf__min_samples_leaf": [10, 20, 50],
     "clf__min_samples_split": [10, 20],
     "clf__criterion": ["gini", "entropy"],
     "clf__class_weight": ["balanced", None]},
    cv=10, scoring="f1", n_jobs=-1,
).fit(X_train, y_train)
dt_model = dt_grid.best_estimator_
print("DT best:", dt_grid.best_params_)

# ----------------- MLP (lighter regularisation) -----------------
print("Training MLP ...")
mlp_grid = GridSearchCV(
    Pipeline([("prep", prep_with_seg),
              ("clf", MLPClassifier(max_iter=1000, random_state=42, early_stopping=True))]),
    {"clf__hidden_layer_sizes": [(64,), (64, 32), (128,)],
     "clf__alpha": [1e-4, 1e-3],
     "clf__learning_rate_init": [0.001, 0.005]},
    cv=10, scoring="f1", n_jobs=-1,
).fit(X_train, y_train)
mlp_model = mlp_grid.best_estimator_
print("MLP best:", mlp_grid.best_params_)

# --------------- Evaluate at 0.5 ----------------
def evaluate(name, model):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, proba), 4),
    }

rows = [evaluate("KNN", knn_model),
        evaluate("Decision Tree", dt_model),
        evaluate("MLP", mlp_model)]
print("\n" + pd.DataFrame(rows).to_string(index=False))

for name, m in [("KNN", knn_model), ("DT", dt_model), ("MLP", mlp_model)]:
    pred = (m.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    print(f"\n{name} confusion matrix:\n", confusion_matrix(y_test, pred))

# --------------- Save ----------------
joblib.dump(knn_model, MODEL_DIR / "knn_model.pkl")
joblib.dump(dt_model,  MODEL_DIR / "dt_model.pkl")
joblib.dump(mlp_model, MODEL_DIR / "mlp_model.pkl")
joblib.dump(prep_with_seg, MODEL_DIR / "preprocessor.pkl")
joblib.dump(prep_no_seg,   MODEL_DIR / "preprocessor_no_seg.pkl")
joblib.dump(kmeans,        MODEL_DIR / "kmeans_model.pkl")
joblib.dump(seg_scaler,    MODEL_DIR / "seg_scaler.pkl")
(MODEL_DIR / "metrics.json").write_text(json.dumps(rows, indent=2))
joblib.dump({"X_train": X_train, "y_train": y_train,
             "X_test":  X_test,  "y_test":  y_test},
            MODEL_DIR / "data_snapshot.pkl")
print(f"\nSaved to {MODEL_DIR}")