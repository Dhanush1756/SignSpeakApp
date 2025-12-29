# ============================================================
# SignSpeak Model Training Script (Version 2)
# Target: 90%+ Accuracy
# ============================================================

import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "data"
SEQUENCE_LENGTH = 30
TOTAL_LANDMARKS = 126  # 2 hands * 21 landmarks * 3 (x,y,z)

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
# 3. Normalize Data (Scale landmarks 0–1)
# ============================================================

X_min = X.min(axis=(1, 2), keepdims=True)
X_max = X.max(axis=(1, 2), keepdims=True)
X = (X - X_min) / (X_max - X_min + 1e-6)  # Avoid division by zero
print("✅ Normalized landmark coordinates to 0–1 range.")

# ============================================================
# 4. Remove Classes with < 2 Samples
# ============================================================

label_counts = Counter(y)
valid_labels = [label for label, count in label_counts.items() if count >= 2]

filtered_indices = [i for i, label in enumerate(y) if label in valid_labels]
X = X[filtered_indices]
y = y[filtered_indices]

print(f"⚠️ Removed {len(label_counts) - len(valid_labels)} class(es) with <2 samples.")
print(f"✅ Remaining gesture classes: {len(valid_labels)}")

# ============================================================
# 5. Encode Labels
# ============================================================

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)
num_classes = len(le.classes_)

# Save encoder for later use (evaluation/inference)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print(f"✅ Encoded {num_classes} gesture classes.")

# ============================================================
# 6. Train-Test Split (Safe Stratified)
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, stratify=y_encoded, random_state=42
)
print(f"✅ Split complete — Train: {len(X_train)}, Test: {len(X_test)}")

# ============================================================
# 7. Define Improved Deep LSTM Model
# ============================================================

model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQUENCE_LENGTH, TOTAL_LANDMARKS)),
    Dropout(0.3),
    LSTM(256, return_sequences=True),
    Dropout(0.3),
    LSTM(128),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# ============================================================
# 8. Train with Callbacks
# ============================================================

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True),
    ModelCheckpoint("best_lstm_model.h5", monitor='val_accuracy', save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    epochs=150,
    batch_size=16,
    validation_split=0.2,
    callbacks=callbacks
)

# ============================================================
# 9. Evaluate on Test Set
# ============================================================

loss, accuracy = model.evaluate(X_test, y_test, verbose=1)
print(f"\n✅ Final Test Accuracy: {accuracy * 100:.2f}%")

# Save the final trained model
model.save("lstm_model_v2.h5")
print("💾 Saved improved model as lstm_model_v2.h5")

# ============================================================
# 10. Plot Accuracy and Loss
# ============================================================

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

print("📊 Training complete — Accuracy/Loss graphs displayed.")
