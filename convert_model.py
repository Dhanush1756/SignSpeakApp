from tensorflow.keras.models import load_model
from tensorflow.keras.layers import LSTM

# Fix deprecated argument for LSTM
class CustomLSTM(LSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop('time_major', None)
        super().__init__(*args, **kwargs)

# Load your .h5 model safely
model = load_model("best_lstm_model.h5", custom_objects={'LSTM': CustomLSTM}, compile=False)

# Save in new .keras format
model.save("best_lstm_model.keras")

print("✅ Successfully converted model to .keras format!")
