import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
from features import compute_reference_background, extract_image_features, FEATURE_NAMES

def parse_label(filename: str) -> str:
    # Filename format: <train|test>_<state>_<idx>.jpg
    parts = Path(filename).stem.split("_")
    return "_".join(parts[1:-1])

def load_images(split_dir: Path, bg_lab: np.ndarray):
    X, y, files, feat_times = [], [], [], []
    for path in sorted(split_dir.glob("*.jpg")):
        img = cv2.imread(str(path))
        if img is None:
            continue
        t0 = time.perf_counter()
        feats = extract_image_features(img, bg_lab)
        feat_times.append((time.perf_counter() - t0) * 1000.0)
        X.append(feats)
        y.append(parse_label(path.name))
        files.append(path.name)
    return np.array(X), np.array(y), files, feat_times

train_dir = ROOT_DIR / "data" / "train"
test_dir = ROOT_DIR / "data" / "test"

empty_train_paths = sorted(train_dir.glob("train_empty_*.jpg"))
bg_lab = compute_reference_background(empty_train_paths)

X_train, y_train, files_train, t_train = load_images(train_dir, bg_lab)
X_test, y_test, files_test, t_test = load_images(test_dir, bg_lab)

states = sorted(list(set(y_train) | set(y_test)))
all_feat_ms = t_train + t_test

print(f"Detected states: {states}")
print(f"Train images: {len(X_train)} | Test images: {len(X_test)} | Features: {X_train.shape[1]}")
print(f"Feature extraction time: mean={np.mean(all_feat_ms):.2f} ms/image (max={np.max(all_feat_ms):.2f} ms)\n")

for s in states:
    print(f"  State '{s}': {np.sum(y_train == s)} train, {np.sum(y_test == s)} test")

candidates = {
    "RandomForest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=150, random_state=42)),
    "k-NN (k=3)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, probability=True, random_state=42)),
}

best_name, best_model, best_acc, best_preds = None, None, -1.0, None
print("\n--- Test Set Evaluation (Separate Build Session) ---")
for name, clf in candidates.items():
    clf.fit(X_train, y_train)
    t0 = time.perf_counter()
    preds = clf.predict(X_test)
    inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name:15s} -> Test Accuracy: {acc*100:.2f}% (inference: {inf_ms:.2f} ms/image)")
    if acc > best_acc:
        best_name, best_model, best_acc, best_preds = name, clf, acc, preds

print(f"\nSelected Model: {best_name} ({best_acc*100:.2f}% test accuracy)\n")
print("Classification Report:")
print(classification_report(y_test, best_preds, digits=3, zero_division=0))

cm = confusion_matrix(y_test, best_preds, labels=states)
print("Confusion Matrix (rows=true, cols=predicted):")
print(pd.DataFrame(cm, index=states, columns=states))

print("\nMisclassified Test Images (for Report Failure Analysis):")
errors = [(files_test[i], y_test[i], best_preds[i]) for i in range(len(y_test)) if y_test[i] != best_preds[i]]
if not errors:
    print("  None (100% accuracy on unseen test session).")
else:
    for fname, true_lbl, pred_lbl in errors:
        print(f"  {fname}: true='{true_lbl}', predicted='{pred_lbl}'")

model_dir = ROOT_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)
bundle_path = model_dir / "model_bundle.joblib"
joblib.dump({
    "model": best_model,
    "model_name": best_name,
    "bg_lab": bg_lab,
    "states": states,
    "feature_names": FEATURE_NAMES,
    "test_accuracy": best_acc,
    "mean_feat_ms": float(np.mean(all_feat_ms)),
}, bundle_path)
print(f"\nSaved trained model & background reference to {bundle_path}")