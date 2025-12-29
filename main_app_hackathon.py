# main_app_hackathon_final_fix.py
# Hackathon-ready SignSpeak (fixed, static model loading, no profiles/settings)

import os
import time
import threading
import requests
import pickle
from collections import deque, Counter, defaultdict
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
from PIL import Image, ImageSequence, ImageTk

import customtkinter as ctk
from tkinter import filedialog, messagebox
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd

# Check for TensorFlow Keras import compatibility
try:
    from tensorflow.keras.models import load_model
except ImportError:
    # Attempt import for older TensorFlow versions or Keras 3
    try:
        import keras
        load_model = keras.models.load_model
    except Exception as e:
        print(f"Failed to import load_model from both tensorflow.keras and keras. Error: {e}")
        load_model = None

# Optional libraries
try:
    from gtts import gTTS
    HAS_GTTS = True
except Exception:
    HAS_GTTS = False

try:
    import firebase_admin
    from firebase_admin import credentials, db
    HAS_FIREBASE = True
except Exception:
    HAS_FIREBASE = False

# ---------------------------
# Configuration
# ---------------------------
SEQUENCE_LENGTH = 30
TOTAL_LANDMARKS = 126
# --- STATIC MODEL CONFIGURATION ---
DEFAULT_MODEL = "best_lstm_model.h5"
DEFAULT_ENCODER = "label_encoder.pkl"
# ----------------------------------
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480

# NOTE: Using a placeholder key here. Replace with your actual key
GROQ_API_KEY = "YOUR_GROQ_API_KEY" 
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

LOGS_DIR = "logs"
ASL_GIFS_DIR = "asl_gifs"
ANALYTICS_CSV = os.path.join(LOGS_DIR, "session_predictions.csv")

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(ASL_GIFS_DIR, exist_ok=True)

# ---------------------------
# Helpers
# ---------------------------
def generate_single_sentence_from_keywords(keywords):
    """Ask Groq for exactly one concise sentence from keywords. Fallback to join."""
    if not keywords:
        return ""
    
    # Check if API key is a placeholder before making request
    if GROQ_API_KEY.startswith("YOUR_GROQ_API"): 
         print("[WARNING] Using placeholder Groq API key, falling back to join.")
         joined = " ".join(keywords).strip()
         sent = joined.capitalize()
         if not sent.endswith("."):
             sent += "."
         return sent

    prompt = (
        "Given these ASL keywords, produce exactly ONE concise natural English sentence "
        "that represents them. Do NOT provide any explanation, list, or extra text — only one sentence. "
        "Keywords: " + " ".join(keywords)
    )
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": GROQ_MODEL, "messages": [{"role": "user", "content": prompt}]}
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=8)
        if resp.status_code == 200:
            res = resp.json()
            text = res["choices"][0]["message"]["content"].strip()
            # Clean up: ensure only one sentence
            text = next((line for line in text.splitlines() if line.strip()), text).strip()
            if "." in text:
                first = text.split(".")[0].strip()
                return first + "." if first else text
            return text
        else:
            print("Groq error:", resp.status_code, resp.text)
    except Exception as e:
        print("Groq request failed:", e)

    # fallback: join keywords into one sentence
    joined = " ".join(keywords).strip()
    sent = joined.capitalize()
    if not sent.endswith("."):
        sent += "."
    return sent

def speak_text(text, lang="en"):
    """Speak text using pyttsx3."""
    if not text:
        return
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        return
    except Exception as e:
        print("pyttsx3 failed:", e)

# Save analytics row
def append_analytics_row(ts, sentence, keywords, label, confidence, source="live"):
    header_needed = not os.path.exists(ANALYTICS_CSV) or os.path.getsize(ANALYTICS_CSV) == 0
    try:
        with open(ANALYTICS_CSV, "a", encoding="utf-8") as f:
            if header_needed:
                f.write("timestamp,sentence,keywords,label,confidence,source\n")
            k = " ".join(keywords).replace(",", " ")
            s = sentence.replace(",", " ")
            f.write(f"{ts},{s},{k},{label},{confidence:.4f},{source}\n")
    except Exception as e:
        print("Failed to append analytics:", e)

# ---------------------------
# Main Hackathon App
# ---------------------------
class SignSpeakHackathon(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("SignSpeak — Hackathon Edition (Fixed)")
        self.geometry("1350x820")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        # State
        self.model_path = DEFAULT_MODEL
        self.encoder_path = DEFAULT_ENCODER
        self.model = None
        self.label_encoder = None
        self.sequence = deque(maxlen=SEQUENCE_LENGTH)
        self.keywords = []
        self.current_sentence = ""
        self.frame_counter = 0
        self.running = True
        self.last_live_update = 0
        self.voice_mode = False
        self.tts_lang = "en" 
        self.confidence_threshold = 0.70 
        self.per_class_counts = Counter()
        self.per_class_conf = defaultdict(list)
        self.history = deque(maxlen=200) 
        
        # Layout: left video + dashboard, right scrollable controls
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)

        # Left container
        left_frame = ctk.CTkFrame(self)
        left_frame.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")
        left_frame.grid_rowconfigure(0, weight=1)
        left_frame.grid_columnconfigure(0, weight=1)

        # Video label
        self.video_label = ctk.CTkLabel(left_frame, width=VIDEO_WIDTH, height=VIDEO_HEIGHT, text="")
        self.video_label.grid(row=0, column=0, padx=8, pady=8)

        # Dashboard area (matplotlib)
        dash_frame = ctk.CTkFrame(left_frame, height=260)
        dash_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self.fig = Figure(figsize=(8,2.2), dpi=100)
        self.ax_counts = self.fig.add_subplot(121)
        self.ax_conf = self.fig.add_subplot(122)
        self.ax_counts.set_title("Top class counts")
        self.ax_conf.set_title("Avg confidence")
        self.canvas = FigureCanvasTkAgg(self.fig, master=dash_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Right: scrollable controls
        right_scroll = ctk.CTkScrollableFrame(self, label_text="Controls & Tools")
        right_scroll.grid(row=0, column=1, padx=12, pady=12, sticky="nsew")
        right_scroll.grid_columnconfigure(0, weight=1)

        # Captured Keywords
        ctk.CTkLabel(right_scroll, text="Captured Keywords:", font=("Arial", 14, "bold")).grid(row=0, column=0, sticky="w", padx=8, pady=(8,2))
        self.keywords_label = ctk.CTkLabel(right_scroll, text="...", wraplength=360, anchor="w")
        self.keywords_label.grid(row=1, column=0, sticky="we", padx=8, pady=(0,8))

        # Live prediction + confidence
        ctk.CTkLabel(right_scroll, text="Live Prediction:", font=("Arial", 12, "bold")).grid(row=2, column=0, sticky="w", padx=8, pady=(4,2))
        self.pred_label = ctk.CTkLabel(right_scroll, text="N/A", anchor="w")
        self.pred_label.grid(row=3, column=0, sticky="we", padx=8, pady=(0,6))
        self.conf_bar = ctk.CTkProgressBar(right_scroll, width=320)
        self.conf_bar.grid(row=4, column=0, padx=8, pady=(0,10))
        self.conf_bar.set(0.0) 

        # Generated sentence
        ctk.CTkLabel(right_scroll, text="Generated Sentence:", font=("Arial", 14, "bold")).grid(row=5, column=0, sticky="w", padx=8, pady=(6,2))
        self.sentence_label = ctk.CTkLabel(right_scroll, text="(No sentence yet)", wraplength=360, anchor="w")
        self.sentence_label.grid(row=6, column=0, sticky="we", padx=8, pady=(0,10))

        # Buttons
        btn_frame = ctk.CTkFrame(right_scroll)
        btn_frame.grid(row=7, column=0, padx=8, pady=6, sticky="we")
        btn_frame.grid_columnconfigure((0,1), weight=1)

        self.gen_btn = ctk.CTkButton(btn_frame, text="Generate Sentence", command=self.generate_sentence_thread)
        self.gen_btn.grid(row=0, column=0, padx=6, pady=6, sticky="ew")
        self.speak_btn = ctk.CTkButton(btn_frame, text="Speak", command=self.speak_sentence_thread)
        self.speak_btn.grid(row=0, column=1, padx=6, pady=6, sticky="ew")

        self.clear_btn = ctk.CTkButton(right_scroll, text="Clear Keywords", command=self.clear_all)
        self.clear_btn.grid(row=8, column=0, padx=8, pady=(6,8), sticky="we")

        # Voice mode switch
        self.voice_switch = ctk.CTkSwitch(right_scroll, text="Voice Mode (Auto speak)", command=self.toggle_voice_mode)
        self.voice_switch.grid(row=9, column=0, padx=8, pady=(0,12), sticky="w")

        # Export analytics button
        self.export_btn = ctk.CTkButton(right_scroll, text="Export Analytics CSV", command=self.export_analytics_csv)
        self.export_btn.grid(row=10, column=0, padx=8, pady=(6,12), sticky="we")

        # Voice -> Sign demo
        ctk.CTkLabel(right_scroll, text="Voice → Sign Demo", font=("Arial", 14, "bold")).grid(row=11, column=0, sticky="w", padx=8, pady=(6,2))
        self.voice_entry = ctk.CTkEntry(right_scroll, placeholder_text="Type phrase to show ASL GIFs")
        self.voice_entry.grid(row=12, column=0, padx=8, pady=(0,6), sticky="we")
        ctk.CTkButton(right_scroll, text="Show ASL GIFs", command=self.voice_to_sign_demo).grid(row=13, column=0, padx=8, pady=(0,12), sticky="we")

        # Footer info
        ctk.CTkLabel(right_scroll, text=f"Model: {os.path.basename(DEFAULT_MODEL)}", font=("Arial", 10)).grid(row=14, column=0, padx=8, pady=(6,12), sticky="w")

        # Mediapipe initialization & model load
        self.cap = cv2.VideoCapture(1)
        cap = cv2.VideoCapture(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2)
        self.mp_drawing = mp.solutions.drawing_utils

        # AUTOMATICALLY LOAD DEFAULT MODEL
        self.load_model_file(DEFAULT_MODEL, DEFAULT_ENCODER)

        # Start background video thread
        threading.Thread(target=self.video_loop, daemon=True).start()

    # ---------------------------
    # Model Loading (Simplified)
    # ---------------------------
    def load_model_file(self, model_path, encoder_path):
        """Loads the model and encoder statically and reliably."""
        if load_model is None:
             messagebox.showerror("Model Load Error", "TensorFlow/Keras model loading is unavailable.")
             return
             
        if not os.path.exists(model_path):
            messagebox.showerror("Model Load Error", f"Model file not found: {model_path}")
            return
        if not os.path.exists(encoder_path):
            messagebox.showerror("Model Load Error", f"Encoder file not found: {encoder_path}")
            return

        try:
            self.model = load_model(model_path, compile=False)
            self.model.compile(optimizer="adam", loss="categorical_crossentropy")
            with open(encoder_path, "rb") as f:
                self.label_encoder = pickle.load(f)
            self.model_path = model_path
            self.encoder_path = encoder_path
            print(f"[INFO] Successfully loaded model: {os.path.basename(model_path)}")
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Failed to load model/encoder: {e}")
            self.model = None

    # ---------------------------
    # Video & prediction loop (no overlay text)
    # ---------------------------
    def video_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            
            self.frame_counter += 1
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # process small input for Mediapipe speed
            small = cv2.resize(rgb, (320, 240))
            result = self.hands.process(small)

            landmarks = []
            if result.multi_hand_landmarks:
                for hl in result.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(frame, hl, self.mp_hands.HAND_CONNECTIONS)
                    for lm in hl.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])

            while len(landmarks) < TOTAL_LANDMARKS:
                landmarks.extend([0.0, 0.0, 0.0])
            self.sequence.append(landmarks)

            # Prediction every 15 frames
            if self.frame_counter % 15 == 0 and len(self.sequence) == SEQUENCE_LENGTH and self.model is not None:
                try:
                    inp = np.array(self.sequence).reshape(1, SEQUENCE_LENGTH, TOTAL_LANDMARKS)
                    pred = self.model.predict(inp, verbose=0)
                    conf = float(np.max(pred))
                    idx = int(np.argmax(pred))
                    label = self.label_encoder.inverse_transform([idx])[0]
                except Exception as e:
                    print("Prediction error:", e)
                    conf = 0.0
                    label = "N/A"

                # UI updates (thread-safe)
                color = "lightgreen" if conf > 0.8 else "orange" if conf > 0.5 else "red"
                self.after(0, lambda l=label, c=conf, col=color: self.pred_label.configure(text=f"{l} ({c*100:.1f}%)", text_color=col))
                self.after(0, lambda c=conf: self.conf_bar.set(c))

                # Add to keywords if confident & not same as last
                if conf >= self.confidence_threshold:
                    if not self.keywords or label != self.keywords[-1]:
                        self.keywords.append(label)
                        self.per_class_counts[label] += 1
                        self.per_class_conf[label].append(conf)
                        ts = datetime.now().isoformat()
                        self.history.appendleft((ts, "", label, conf))
                        
                        self.after(0, self.update_keywords_label)
                        
                        if time.time() - self.last_live_update > 3:
                            preview = " ".join(self.keywords).strip().capitalize()
                            if preview and not preview.endswith("."):
                                preview += "."
                            self.after(0, lambda p=preview: self.sentence_label.configure(text=f"(Live preview) {p}"))
                            self.last_live_update = time.time()
                            
                        # Analytics
                        append_analytics_row(ts, "", list(self.keywords), label, conf, source="live")
                        self.after(0, self.update_dashboard)

            # Display frame (no text overlay)
            # Display frame (now includes drawn landmarks)

            drawn_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
            pil = Image.fromarray(drawn_rgb).resize((VIDEO_WIDTH, VIDEO_HEIGHT)) # <-- Use the DRAWN BGR frame
            ctk_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(VIDEO_WIDTH, VIDEO_HEIGHT))
            self.after(0, lambda img=ctk_img: self.video_label.configure(image=img) or setattr(self.video_label, "ctk_img", img))

            time.sleep(0.01)
        self.cap.release()

    def update_keywords_label(self):
        text = " ".join(self.keywords[-40:]) if self.keywords else "..."
        self.keywords_label.configure(text=text)

    def update_dashboard(self):
        self.ax_counts.clear()
        self.ax_conf.clear()
        most_common = self.per_class_counts.most_common(6)
        labels = [l for l, _ in most_common]
        counts = [c for _, c in most_common]
        self.ax_counts.bar(labels, counts, color="tab:blue")
        self.ax_counts.set_title("Top class counts")
        
        avg_conf = []
        for lab in labels:
            vals = self.per_class_conf.get(lab, [])
            avg_conf.append(np.mean(vals) if vals else 0)
            
        self.ax_conf.bar(labels, avg_conf, color="tab:orange")
        self.ax_conf.set_title("Avg confidence")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ---------------------------
    # Sentence generation & TTS
    # ---------------------------
    def generate_sentence_thread(self):
        threading.Thread(target=self.generate_sentence, daemon=True).start()

    def generate_sentence(self):
        sentence = generate_single_sentence_from_keywords(self.keywords)
        display = sentence if sentence else "(no sentence)"
        self.current_sentence = sentence
        ts = datetime.now().isoformat()
        
        self.after(0, lambda s=display: self.sentence_label.configure(text=s))
        
        label = self.history[0][2] if self.history else ""
        conf = self.history[0][3] if self.history else 0.0
        append_analytics_row(ts, sentence, list(self.keywords), label, conf, source="manual")

        if self.history:
            old_ts, _, old_label, old_conf = self.history.popleft()
            self.history.appendleft((old_ts, sentence, old_label, old_conf))
        else:
             self.history.appendleft((ts, sentence, "", 0.0))
        
        self.after(0, self.update_dashboard)
        
        if self.voice_mode and sentence:
            threading.Thread(target=speak_text, args=(sentence, self.tts_lang), daemon=True).start()

    def speak_sentence_thread(self):
        if self.current_sentence:
            threading.Thread(target=speak_text, args=(self.current_sentence, self.tts_lang), daemon=True).start()
        else:
            def gen_then_speak():
                self.generate_sentence()
                if self.current_sentence:
                    speak_text(self.current_sentence, self.tts_lang)
            threading.Thread(target=gen_then_speak, daemon=True).start()

    def clear_all(self):
        self.keywords = []
        self.current_sentence = ""
        self.per_class_counts.clear()
        self.per_class_conf.clear()
        self.history.clear()
        self.after(0, lambda: self.keywords_label.configure(text="..."))
        self.after(0, lambda: self.sentence_label.configure(text="(No sentence yet)"))
        self.after(0, lambda: self.pred_label.configure(text="N/A"))
        self.after(0, lambda: self.conf_bar.set(0.0))
        self.after(0, self.update_dashboard)

    def toggle_voice_mode(self):
        self.voice_mode = not self.voice_mode
        print("[INFO] Voice mode:", self.voice_mode)

    # ---------------------------
    # Export & voice->sign demo FIX
    # ---------------------------
    def export_analytics_csv(self):
        if not os.path.exists(ANALYTICS_CSV):
            messagebox.showinfo("Export", "No analytics yet for this session.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile=f"analytics_{int(time.time())}.csv")
        if not out:
            return
        try:
            import shutil
            shutil.copy(ANALYTICS_CSV, out)
            messagebox.showinfo("Export", f"Saved analytics to {out}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def voice_to_sign_demo(self):
        phrase = self.voice_entry.get().strip()
        if not phrase:
            messagebox.showinfo("Voice→Sign", "Enter a phrase.")
            return
        # Clean phrase and get words
        clean_phrase = "".join(c if c.isalpha() or c.isspace() else " " for c in phrase).lower()
        words = clean_phrase.split()
        
        if not words:
            messagebox.showinfo("Voice→Sign", "Enter valid words.")
            return
            
        # Start the GUI handling in the main thread
        self._show_gifs_window(words)

    def _show_gifs_window(self, words, delay=1.0):
        """FIXED: Uses self.after calls to safely sequence GIF animations and window destruction."""
        
        if not self.winfo_exists():
             return

        win = ctk.CTkToplevel(self)
        win.title("Voice → ASL Demo")
        win.geometry("420x420")
        win.resizable(False, False)
        
        # 🌟 FIX: Bring the pop-up window to the front and make it modal
        win.attributes('-topmost', True)
        win.grab_set()
        # 🌟 End FIX

        lbl = ctk.CTkLabel(win, text="ASL GIFs", font=("Arial", 14, "bold"))
        lbl.pack(pady=6)
        img_label = ctk.CTkLabel(win, text="Loading...")
        img_label.pack(pady=6)
        
        current_word_idx = 0
        
        def destroy_window():
            # Release the grab before destroying
            if win.winfo_exists():
                win.grab_release()
                win.destroy()

        def animate_gif(gif_frames, index, word_label, frames_count):
            """Animates a single GIF frame by frame."""
            if not win.winfo_exists() or not gif_frames:
                return

            frame = gif_frames[index]
            img_label.configure(image=frame, text="")
            img_label.image = frame # Keep reference

            # Loop GIF (continue animation until one loop is done)
            next_index = (index + 1) % frames_count
            
            if next_index != 0:
                self.after(60, animate_gif, gif_frames, next_index, word_label, frames_count)
            else:
                # GIF completed one loop, wait for the inter-word delay
                self.after(int(delay * 1000), show_next_word)

        def show_next_word():
            nonlocal current_word_idx
            
            if not self.winfo_exists() or not win.winfo_exists():
                return
                
            if current_word_idx >= len(words):
                # All words have been processed. Schedule final window destruction.
                self.after(int(delay * 1000), destroy_window)
                return

            w = words[current_word_idx]
            gif_path = os.path.join(ASL_GIFS_DIR, f"{w}.gif")
            
            img_label.configure(text=f"Showing: {w.upper()}", image=None)
            
            frames = []
            try:
                if os.path.exists(gif_path):
                    pil = Image.open(gif_path)
                    for frame in ImageSequence.Iterator(pil):
                        frames.append(ImageTk.PhotoImage(frame.copy().resize((380, 300))))
                else:
                    img_label.configure(text=f"GIF not found for: {w.upper()}")
                    current_word_idx += 1
                    self.after(int(delay * 1000), show_next_word) 
                    return
            except Exception as e:
                print(f"GIF load error for {w}:", e)
                current_word_idx += 1
                self.after(int(delay * 1000), show_next_word)
                return
            
            frames_count = len(frames)
            current_word_idx += 1
            
            # Start animation for the current word
            self.after(10, animate_gif, frames, 0, w.upper(), frames_count)

        # Start the sequence
        self.after(10, show_next_word)
        
    # ---------------------------
    # Shutdown FIX (for CustomTkinter stability)
    # ---------------------------
    def on_closing(self):
        self.running = False
        time.sleep(0.2)
        
        # Process pending events for robust shutdown
        self.update_idletasks() 
        
        # Stop the mainloop and destroy the window
        self.quit() 
        self.destroy()

# ---------------------------
# Run
# ---------------------------
if __name__ == "__main__":
    app = SignSpeakHackathon()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()