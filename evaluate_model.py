# ============================================================
# SignSpeak Model Evaluation Script — TensorFlow 2.15 Compatible
# ============================================================

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "data"               # Folder containing gesture subfolders
MODEL_PATH = "best_lstm_model.h5"  # Model trained using TF 2.15
SEQUENCE_LENGTH = 30             # Frames per gesture
TOTAL_LANDMARKS = 126            # 2 hands × 21 landmarks × 3 coords (x,y,z)

# ============================================================
# 2. Load Dataset
# ============================================================

labels = [d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]
X, y = [], []

for label in labels:
    folder = os.path.join(DATA_PATH, label)
    for file in os.listdir(folder):
        if file.endswith(".npy"):
            data = np.load(os.path.join(folder, file))
            if data.shape == (SEQUENCE_LENGTH, TOTAL_LANDMARKS):
                X.append(data)
                y.append(label)
            else:
                print(f"⚠️ Skipping {file} (invalid shape {data.shape})")

X = np.array(X)
y = np.array(y)

print(f"✅ Loaded {len(X)} samples across {len(set(y))} gesture classes.")

# ============================================================
# 3. Normalize Landmark Coordinates (0–1)
# ============================================================

X_min = X.min(axis=(1, 2), keepdims=True)
X_max = X.max(axis=(1, 2), keepdims=True)
X = (X - X_min) / (X_max - X_min + 1e-6)
print("✅ Normalized landmark coordinates to 0–1 range (same as training).")

# ============================================================
# 4. Remove classes with <2 samples
# ============================================================

label_counts = Counter(y)
labels_to_keep = [label for label, count in label_counts.items() if count >= 2]
filtered_X = [X[i] for i, label in enumerate(y) if label in labels_to_keep]
filtered_y = [y[i] for i, label in enumerate(y) if label in labels_to_keep]

X = np.array(filtered_X)
y = np.array(filtered_y)

if len(label_counts) != len(labels_to_keep):
    print(f"⚠️ Removed {len(label_counts) - len(labels_to_keep)} class(es) with only one sample.")
print(f"✅ Classes remaining: {sorted(labels_to_keep)}")

# ============================================================
# 5. Load Original Label Encoder
# ============================================================

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Filter only valid labels
valid_indices = [i for i, label in enumerate(y) if label in le.classes_]
X = X[valid_indices]
y = y[valid_indices]

y_encoded = le.transform(y)
y_categorical = to_categorical(y_encoded, num_classes=len(le.classes_))
print(f"✅ Label encoding complete with {len(le.classes_)} total classes (matching model).")

# ============================================================
# 6. Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, stratify=y_encoded, random_state=42
)
print(f"✅ Split complete — Train: {len(X_train)}, Test: {len(X_test)}")

# ============================================================
# 7. Load Model (No custom objects needed for TF 2.15)
# ============================================================

model = load_model(MODEL_PATH, compile=False)
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("✅ Model loaded and compiled successfully.")
print(f"Model expects {model.output_shape[-1]} output neurons.")

# ============================================================
# 8. Evaluate Model
# ============================================================

loss, accuracy = model.evaluate(X_test, y_test, verbose=1)
print(f"\n✅ Model Test Accuracy: {accuracy * 100:.2f}%")

# ============================================================
# 9. Detailed Metrics
# ============================================================

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

actual_labels_in_test = np.unique(y_true_classes)
target_names_for_report = [le.classes_[i] for i in actual_labels_in_test]

print("\nClassification Report:\n")
print(classification_report(
    y_true_classes, y_pred_classes,
    labels=actual_labels_in_test,
    target_names=target_names_for_report
))

# ============================================================
# 10. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_true_classes, y_pred_classes, labels=actual_labels_in_test)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names_for_report,
            yticklabels=target_names_for_report)
plt.title("Confusion Matrix — SignSpeak Model")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()
# ============================================================
# 10.5 Multi-Class ROC Curve + AUC Score
# ============================================================

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

num_classes = len(le.classes_)

# Binarize the true labels (needed for multi-class ROC)
y_test_binarized = label_binarize(y_true_classes, classes=list(range(num_classes)))
y_pred_binarized = y_pred  # model predicted probabilities

# Plot ROC Curve for each class
plt.figure(figsize=(12, 10))

for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_pred_binarized[:, i])
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{le.classes_[i]} (AUC = {roc_auc:.2f})")

# Plot diagonal reference line
plt.plot([0, 1], [0, 1], 'k--', label="Random Guessing")

plt.title("Multi-Class ROC Curve — SignSpeak Model")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.legend(loc="lower right")
plt.grid()
plt.tight_layout()
plt.show()

print("✅ ROC Curve generated successfully.")

# ============================================================
# 11. Save Predictions (optional)
# ============================================================

np.save("y_true.npy", y_true_classes)
np.save("y_pred.npy", y_pred_classes)
print("📁 Saved predictions as y_true.npy and y_pred.npy for reference.")
