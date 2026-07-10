# SignSpeak 🤟

SignSpeak is a real-time American Sign Language (ASL) to English translator. It uses your webcam to track hand landmarks, runs them through an LSTM model to recognize signs, and turns the recognized signs into natural English sentences — with live subtitles, text-to-speech, and session logging.

## Features

- **Live sign recognition** — real-time hand landmark tracking (MediaPipe) + LSTM classification (TensorFlow/Keras)
- **Confidence-coded predictions** — color-coded confidence bar (green/orange/red) so you know how sure the model is
- **Subtitle overlay** — recent recognized keywords shown directly on the video feed
- **Sentence generation** — captured ASL keywords are converted into a natural English sentence using the Groq LLM API
- **Live sentence preview** — auto-updates every few seconds as you keep signing
- **Voice Mode** — auto speaks generated sentences out loud (pyttsx3 text-to-speech)
- **History panel** — shows the last 5 generated sentences with timestamps
- **Session logging & export** — every generated sentence is logged, and can be exported to a timestamped `.txt` file
- **Dark-themed GUI** built with CustomTkinter

## How it works

1. **Data collection** (`collect_data.py`) — captures webcam frames, extracts 2-hand landmarks (21 landmarks × 3 coords × 2 hands = 126 features) per frame using MediaPipe, groups them into 30-frame sequences, and saves each sequence as a labeled `.npy` file under `data/<label>/`.
2. **Training** (`train_model.py` / `train_model_v2.py`) — trains an LSTM model on the collected sequences to classify ASL gestures.
3. **Evaluation** (`evaluate_model.py`) — evaluates the trained model's accuracy on held-out data.
4. **Conversion** (`convert_model.py`) — converts/prepares the trained model for use in the app (e.g. for TensorFlow 2.15 compatibility).
5. **Inference app** (`main_app.py`, and a lighter `main_app_hackathon.py` variant) — runs the live webcam GUI: tracks hands frame-by-frame, feeds 30-frame sequences into the trained LSTM (`best_lstm_model.h5`), predicts the current sign, accumulates confident predictions as keywords, and periodically calls the Groq API to turn the keyword list into a coherent English sentence — with optional auto text-to-speech.

## Tech stack

| Purpose | Library |
|---|---|
| Hand tracking | MediaPipe |
| Sign classification | TensorFlow / Keras (LSTM) |
| GUI | CustomTkinter |
| Video capture & rendering | OpenCV, Pillow |
| Sentence generation | Groq API (`llama-3.1-8b-instant`) |
| Text-to-speech | pyttsx3 |
| Data handling | NumPy, pandas, scikit-learn |
| Visualization (training) | Matplotlib, seaborn |

## Getting started

### Prerequisites
- Python 3.9–3.11 recommended (for TensorFlow 2.15 compatibility)
- A webcam
- A [Groq API key](https://console.groq.com/) (free tier available)

### Installation

```bash
git clone https://github.com/Dhanush1756/SignSpeakApp.git
cd SignSpeakApp
pip install -r requirements.txt
```

### Set up your Groq API key
Open `main_app.py` and replace:
```python
GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```
with your actual key. (Consider moving this to an environment variable before sharing/deploying the project.)

### Collect your own training data (optional)
If you want to train on your own gestures:
```bash
python collect_data.py
```
Press **Enter** to label a gesture, sign it in front of the camera, then repeat for each gesture class you want to capture.

### Train the model
```bash
python train_model.py
# or the newer version:
python train_model_v2.py
```

### Evaluate
```bash
python evaluate_model.py
```

### Convert the model (if needed for your TF version)
```bash
python convert_model.py
```

### Run the app
```bash
python main_app.py
```
Make sure `best_lstm_model.h5` and `label_encoder.pkl` are present in the project root (produced by the training/conversion steps above).

## Project structure

```
SignSpeakApp/
├── collect_data.py         # Webcam-based landmark data collection
├── train_model.py          # LSTM model training
├── train_model_v2.py       # Updated training pipeline
├── evaluate_model.py       # Model evaluation
├── convert_model.py        # Model conversion/compatibility fixes
├── main_app.py             # Full-featured desktop app (main entry point)
├── main_app_hackathon.py   # Lighter/demo variant of the app
├── requirements.txt
└── .gitignore
```

## Notes

- The model in `main_app.py` is configured for **86.8% accuracy** with `best_lstm_model.h5`.
- Logs are saved to `logs/session.txt`; exports go to `logs/session_export_<timestamp>.txt`.
- Currently trained/tested on hand-only gestures (no facial expression or body pose tracking).

## Roadmap ideas
- [ ] Move API key to environment variables / config file
- [ ] Add support for two-handed and facial-expression-dependent signs
- [ ] Package as a standalone executable
- [ ] Add a sample dataset or pretrained model download link

## License
Not specified yet — consider adding a `LICENSE` file (MIT is a common default for student/open projects).
