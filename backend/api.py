from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import uvicorn
import pickle

# Load trained model
model = load_model("backend/model/sentiment_model.h5")

# Load saved tokenizer
with open("backend/model/tokenizer.pkl", "rb") as handle:
    tokenizer = pickle.load(handle)

# Parameters
maxlen = 200  # same length used during training

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def encode_text(text):
    # Convert text to sequence using trained tokenizer
    seq = tokenizer.texts_to_sequences([text])
    return pad_sequences(seq, maxlen=maxlen)

@app.post("/predict")
async def predict(text: str = Form(...)):
    sequence = encode_text(text)
    prediction = model.predict(sequence)[0][0]
    sentiment = "Positive" if prediction > 0.5 else "Negative"
    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": float(prediction)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
