import cv2
import numpy as np
import os
from datetime import datetime
import mediapipe as mp

# --- Setup ---
DATA_PATH = "data"
SEQUENCE_LENGTH = 30
# 2 hands * 21 landmarks/hand * 3 coordinates (x, y, z)
TOTAL_LANDMARKS = 2 * 21 * 3 # = 126

# --- MediaPipe Hands ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2)
mp_drawing = mp.solutions.drawing_utils

# --- Webcam ---
cap = cv2.VideoCapture(0)
sequence = []
current_label = None
counter = 0

print("Press ENTER to enter a gesture label.")
print("Type 'q' as label to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    landmarks = []
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw landmarks on the frame
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Extract landmarks
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
    
    # *** CRUCIAL FIX ***
    # Pad with zeros if landmarks are missing (e.g., only one hand detected or no hands)
    # This ensures the data shape is *always* (126,)
    while len(landmarks) < TOTAL_LANDMARKS:
        landmarks.extend([0.0, 0.0, 0.0])

    # Add to sequence
    sequence.append(landmarks)

    # Save sequence when full
    if len(sequence) == SEQUENCE_LENGTH and current_label:
        folder_path = os.path.join(DATA_PATH, current_label)
        os.makedirs(folder_path, exist_ok=True)
        
        file_name = f'{current_label}_{datetime.now().strftime("%Y%m%d%H%M%S%f")}.npy'
        np.save(os.path.join(folder_path, file_name), np.array(sequence))
        
        counter += 1
        sequence = [] # Reset sequence

    # Display info
    cv2.putText(frame, f'Label: {current_label} | Count: {counter}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f'Frames: {len(sequence)}/{SEQUENCE_LENGTH}', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.namedWindow('Data Collection - Press ENTER to set label, Q to quit', cv2.WINDOW_NORMAL)
    cv2.imshow('Data Collection - Press ENTER to set label, Q to quit', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('\r') or key == 13:  # ENTER key
        current_label = input("Enter gesture label (or 'q' to quit): ").strip().lower()
        if current_label == 'q':
            break
        counter = 0
        sequence = []
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()