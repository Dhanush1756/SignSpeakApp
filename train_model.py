
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import pickle

DATA_PATH = "data"
SEQUENCE_LENGTH = 30
TOTAL_LANDMARKS = 126 # 2 * 21 * 3

labels = os.listdir(DATA_PATH)
# Filter out any non-directory files like .DS_Store
labels = [name for name in labels if os.path.isdir(os.path.join(DATA_PATH, name))]

print(f"Found labels: {labels}")

X, y = [], []
for label in labels:
    folder = os.path.join(DATA_PATH, label)
    for file in os.listdir(folder):
        if file.endswith(".npy"):
            data = np.load(os.path.join(folder, file))
            # Ensure data has the correct shape
            if data.shape == (SEQUENCE_LENGTH, TOTAL_LANDMARKS):
                X.append(data)
                y.append(label)
            else:
                print(f"Skipping file with incorrect shape: {os.path.join(folder, file)}")

X = np.array(X)
y = np.array(y)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Save label encoder
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# Model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQUENCE_LENGTH, TOTAL_LANDMARKS)),
    LSTM(64),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(len(labels), activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

print(f"\nTraining model on {len(X)} samples...")
model.fit(X, y_categorical, epochs=50, validation_split=0.2) # Added validation split

# Save model
model.save('lstm_model.h5')
print("\nModel saved as lstm_model.h5")
print("Label encoder saved as label_encoder.pkl")