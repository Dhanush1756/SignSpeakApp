"""
SignSpeak - Balanced Version
Features:
 - Live prediction + confidence (color coded)
 - Subtitle overlay on video
 - Live sentence preview (auto)
 - Voice Mode (auto speak)
 - History panel (last 5 sentences with timestamps)
 - Export logs to file
Compatible with TensorFlow 2.15 (use best_lstm_model.h5)
"""

import customtkinter as ctk
import cv2
import numpy as np
import mediapipe as mp
import pickle
import requests
import pyttsx3
import threading
import time
from tensorflow.keras.models import load_model
from collections import deque, deque as collections_deque
from datetime import datetime
from PIL import Image

# -----------------------------
# Configuration
# -----------------------------
SEQUENCE_LENGTH = 30
TOTAL_LANDMARKS = 126
MODEL_PATH = "best_lstm_model.h5"   # best model (86.8%)
ENCODER_PATH = "label_encoder.pkl"
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480

GROQ_API_KEY = "YOUR_GROQ_API_KEY"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

LOG_FILE = "logs/session.txt"  # export logs

# -----------------------------
# Helper: Groq API
# -----------------------------
def generate_sentence_from_keywords(keywords):
    if not keywords:
        return "No keywords captured."
    prompt = f"Convert these ASL keywords into a natural English sentence: {' '.join(keywords)}"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": prompt}]}
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            print("Groq error:", resp.text)
            return "Could not generate sentence."
    except Exception as e:
        print("Groq request failed:", e)
        return "API request failed."

# -----------------------------
# App
# -----------------------------
class SignSpeakApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("SignSpeak - Balanced")
        self.geometry("1100x720")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # state
        self.sequence = deque(maxlen=SEQUENCE_LENGTH)
        self.keywords = []
        self.current_sentence = ""
        self.running = True
        self.frame_counter = 0
        self.last_live_update = time.time()
        self.voice_mode_enabled = False

        # history: deque of (timestamp, sentence)
        self.history = collections_deque(maxlen=50)  # keep last 50 in memory
        # ensure logs folder exists
        import os
        os.makedirs("logs", exist_ok=True)

        # load model & encoder
        try:
            self.model = load_model(MODEL_PATH)
            with open(ENCODER_PATH, "rb") as f:
                self.label_encoder = pickle.load(f)
        except Exception as e:
            print("Model load error:", e)
            ctk.CTkLabel(self, text=f"Error loading model/encoder:\n{e}", text_color="red").pack(pady=40)
            self.running = False
            return

        # mediapipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2)
        self.mp_drawing = mp.solutions.drawing_utils

        # tts
        self.tts_engine = pyttsx3.init()

        # camera
        self.cap = cv2.VideoCapture(0)

        # layout
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # left: video + subtitle + prediction + confidence bar
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")
        self.video_label = ctk.CTkLabel(self.video_frame, text="", width=VIDEO_WIDTH, height=VIDEO_HEIGHT)
        self.video_label.pack(padx=8, pady=8, fill="both", expand=True)

        # subtitle overlay label (small, displayed below video)
        self.subtitle_label = ctk.CTkLabel(self.video_frame, text="", font=("Arial", 16), wraplength=VIDEO_WIDTH)
        self.subtitle_label.pack(pady=(4,8))

        # prediction and confidence
        self.prediction_label = ctk.CTkLabel(self.video_frame, text="Waiting...", font=("Arial", 16, "bold"))
        self.prediction_label.pack(pady=(0,4))
        # confidence meter: use CTkProgressBar
        self.confidence_bar = ctk.CTkProgressBar(self.video_frame, width=VIDEO_WIDTH-60)
        self.confidence_bar.pack(pady=(0,10))
        self.confidence_bar.set(0.0)

        # right: controls, history, sentence
        self.controls_frame = ctk.CTkFrame(self)
        self.controls_frame.grid(row=0, column=1, padx=12, pady=12, sticky="nsew")
        self.controls_frame.grid_rowconfigure(0, weight=1)
        self.controls_frame.grid_rowconfigure(1, weight=1)
        self.controls_frame.grid_rowconfigure(2, weight=1)

        # keywords area
        kw_frame = ctk.CTkFrame(self.controls_frame)
        kw_frame.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")
        ctk.CTkLabel(kw_frame, text="Captured Keywords:", font=("Arial", 14, "bold")).pack(pady=(6,2))
        self.keywords_label = ctk.CTkLabel(kw_frame, text="...", font=("Arial", 14), wraplength=260)
        self.keywords_label.pack(pady=6, padx=6)

        # sentence area + live preview
        sent_frame = ctk.CTkFrame(self.controls_frame)
        sent_frame.grid(row=1, column=0, padx=6, pady=6, sticky="nsew")
        ctk.CTkLabel(sent_frame, text="Generated Sentence:", font=("Arial", 14, "bold")).pack(pady=(6,2))
        self.sentence_label = ctk.CTkLabel(sent_frame, text="Press Generate or sign live.", font=("Arial", 14), wraplength=260)
        self.sentence_label.pack(pady=6, padx=6)

        # buttons + voice mode + export
        btn_frame = ctk.CTkFrame(self.controls_frame)
        btn_frame.grid(row=2, column=0, padx=6, pady=6, sticky="nsew")
        btn_frame.grid_columnconfigure(0, weight=1)
        btn_frame.grid_columnconfigure(1, weight=1)

        self.generate_btn = ctk.CTkButton(btn_frame, text="Generate Sentence", command=self.generate_sentence_thread)
        self.generate_btn.grid(row=0, column=0, columnspan=2, padx=8, pady=6, sticky="ew")

        self.speak_btn = ctk.CTkButton(btn_frame, text="Speak", command=self.speak_sentence_thread)
        self.speak_btn.grid(row=1, column=0, padx=6, pady=6, sticky="ew")
        self.clear_btn = ctk.CTkButton(btn_frame, text="Clear", command=self.clear_all)
        self.clear_btn.grid(row=1, column=1, padx=6, pady=6, sticky="ew")

        self.voice_switch = ctk.CTkSwitch(btn_frame, text="Voice Mode (Auto)", command=self.toggle_voice_mode)
        self.voice_switch.grid(row=2, column=0, columnspan=2, pady=8)

        self.export_btn = ctk.CTkButton(btn_frame, text="Export Logs", command=self.export_logs)
        self.export_btn.grid(row=3, column=0, columnspan=2, padx=8, pady=6, sticky="ew")

        # small label showing which model loaded
        ctk.CTkLabel(self.controls_frame, text=f"Model: {MODEL_PATH}", font=("Arial", 10)).grid(row=3, column=0, pady=(6,0))

        # bottom-right: History panel (last 5)
        hist_frame = ctk.CTkFrame(self, width=320, height=220)
        hist_frame.place(relx=0.74, rely=0.62)
  # placed inside window area
        ctk.CTkLabel(hist_frame, text="History (last 5):", font=("Arial", 12, "bold")).pack(anchor="nw", padx=6, pady=6)
        self.history_box = ctk.CTkTextbox(hist_frame, width=300, height=160)
        self.history_box.pack(padx=6, pady=6)
        self.update_history_ui()  # initially empty

        # start video thread
        if self.running:
            threading.Thread(target=self.video_loop, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    # -----------------------------
    # Video / GUI helpers
    # -----------------------------
    def update_gui_image(self, img_pil):
        ctk_img = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(VIDEO_WIDTH, VIDEO_HEIGHT))
        self.video_label.configure(image=ctk_img)
        self.video_label.ctk_img = ctk_img

    def video_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            self.frame_counter += 1
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # process small for speed
            rgb_small = cv2.resize(rgb, (320, 240))
            results = self.hands.process(rgb_small)

            landmarks = []
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # draw on original frame (not resized)
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])

            # pad
            while len(landmarks) < TOTAL_LANDMARKS:
                landmarks.extend([0.0, 0.0, 0.0])
            self.sequence.append(landmarks)

            # subtitle overlay: show current live keywords as overlay text on frame
            subtitle_text = " ".join(self.keywords[-6:]) if self.keywords else ""
            # write subtitle onto frame
            if subtitle_text:
                cv2.rectangle(frame, (0, VIDEO_HEIGHT - 60), (VIDEO_WIDTH, VIDEO_HEIGHT), (0,0,0), -1)
                cv2.putText(frame, subtitle_text, (10, VIDEO_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

            # prediction every ~15 frames
            if self.frame_counter % 15 == 0 and len(self.sequence) == SEQUENCE_LENGTH:
                x = np.array(self.sequence).reshape(1, SEQUENCE_LENGTH, TOTAL_LANDMARKS)
                pred = self.model.predict(x, verbose=0)
                conf = float(np.max(pred))
                idx = int(np.argmax(pred))
                label = self.label_encoder.inverse_transform([idx])[0]

                # update prediction label + confidence bar (thread-safe)
                color = "lightgreen" if conf > 0.8 else "orange" if conf > 0.5 else "red"
                self.after(0, lambda l=label, c=conf, col=color: self.prediction_label.configure(
                    text=f"{l.upper()} ({c*100:.1f}%)", text_color=col))
                self.after(0, lambda c=conf: self.confidence_bar.set(c))

                # if confident, append to keywords and update labels/history
                if conf > 0.7:
                    if not self.keywords or label != self.keywords[-1]:
                        self.keywords.append(label)
                        self.after(0, self.update_keywords_label)
                        # live sentence update every 3s
                        if time.time() - self.last_live_update > 3:
                            threading.Thread(target=self.live_sentence_update, daemon=True).start()
                            self.last_live_update = time.time()

            # convert and display
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((VIDEO_WIDTH, VIDEO_HEIGHT))
            self.after(0, lambda img=pil_img: self.update_gui_image(img))
            time.sleep(0.01)

        self.cap.release()

    # -----------------------------
    # Sentence / History / TTS
    # -----------------------------
    def update_keywords_label(self):
        self.keywords_label.configure(text=" ".join(self.keywords[-30:]))

    def live_sentence_update(self):
        sentence = generate_sentence_from_keywords(self.keywords)
        self.current_sentence = sentence
        self.after(0, lambda: self.sentence_label.configure(text=f"(Live) {sentence}"))
        # add to history and log
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history.appendleft((ts, sentence))
        self.update_history_ui()
        self.append_log(ts, sentence)
        # auto speak if enabled
        if self.voice_mode_enabled and sentence:
            threading.Thread(target=self.speak_sentence, daemon=True).start()

    def generate_sentence_thread(self):
        self.sentence_label.configure(text="Generating...")
        threading.Thread(target=self.generate_sentence, daemon=True).start()

    def generate_sentence(self):
        sentence = generate_sentence_from_keywords(self.keywords)
        self.current_sentence = sentence
        self.after(0, lambda: self.sentence_label.configure(text=sentence))
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history.appendleft((ts, sentence))
        self.update_history_ui()
        self.append_log(ts, sentence)

    def speak_sentence_thread(self):
        threading.Thread(target=self.speak_sentence, daemon=True).start()

    def speak_sentence(self):
        if self.current_sentence:
            try:
                self.tts_engine.say(self.current_sentence)
                self.tts_engine.runAndWait()
            except Exception as e:
                print("TTS error:", e)

    def clear_all(self):
        self.keywords = []
        self.current_sentence = ""
        self.update_keywords_label()
        self.sentence_label.configure(text="Press Generate or sign live.")
        self.prediction_label.configure(text="Waiting...", text_color="white")
        self.confidence_bar.set(0.0)

    def toggle_voice_mode(self):
        self.voice_mode_enabled = not self.voice_mode_enabled
        print("[INFO] Voice mode:", self.voice_mode_enabled)

    # -----------------------------
    # History & Logging
    # -----------------------------
    def update_history_ui(self):
        # show last 5 entries
        self.history_box.configure(state="normal")
        self.history_box.delete("0.0", "end")
        for i, (ts, s) in enumerate(list(self.history)[:5]):
            self.history_box.insert("end", f"{ts}  •  {s}\n\n")
        self.history_box.configure(state="disabled")

    def append_log(self, ts, sentence):
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"{ts}\t{sentence}\n")
        except Exception as e:
            print("Log write failed:", e)

    def export_logs(self):
        # Copy session log to a timestamped file
        try:
            out_name = f"logs/session_export_{int(time.time())}.txt"
            with open(out_name, "w", encoding="utf-8") as out:
                out.write("Timestamp\tSentence\n")
                if self.history:
                    for ts, s in list(self.history):
                        out.write(f"{ts}\t{s}\n")
            ctk.CTkMessageBox(title="Export", message=f"Exported to {out_name}")
        except Exception as e:
            print("Export failed:", e)
            ctk.CTkMessageBox(title="Export Error", message="Export failed. See console.")

    # -----------------------------
    # Shutdown
    # -----------------------------
    def on_closing(self):
        self.running = False
        # allow thread to stop
        self.after(300, self.destroy)

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    app = SignSpeakApp()
    app.mainloop()
