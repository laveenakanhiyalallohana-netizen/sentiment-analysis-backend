import pickle
import numpy as np
import joblib
import tensorflow as tf
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from huggingface_hub import hf_hub_download
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Hugging Face repository containing all trained models
MODEL_REPO = "Laveenapohani/sentiment-svm"

app = FastAPI(title="Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model variables
svm_model = None
nb_model = None
lstm_model = None
lstm_tokenizer = None
bert_model = None
bert_tokenizer = None
models_ready = False
loading_error = None


def get_model_file(filename):
    return hf_hub_download(
        repo_id=MODEL_REPO,
        filename=filename
    )


def get_sentiment(prediction):
    return "Positive" if int(prediction) == 1 else "Negative"


@app.on_event("startup")
def load_models():
    global svm_model, nb_model
    global lstm_model, lstm_tokenizer
    global bert_model, bert_tokenizer
    global models_ready, loading_error

    try:
        print("Loading SVM...")
        svm_model = joblib.load(
            get_model_file("svm_model.joblib")
        )

        print("Loading Naive Bayes...")
        nb_model = joblib.load(
            get_model_file("nb_model.joblib")
        )

        print("Loading LSTM...")
        lstm_model = tf.keras.models.load_model(
            get_model_file("lstm_model.keras"),
            compile=False
        )

        with open(get_model_file("lstm_tokenizer.pkl"), "rb") as f:
            lstm_tokenizer = pickle.load(f)

        print("Loading BERT...")
        bert_tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)

        bert_model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_REPO
        )

        bert_model.to("cpu")
        bert_model.eval()

        models_ready = True
        print("All four models loaded successfully!")

    except Exception as error:
        loading_error = str(error)
        print("MODEL LOADING ERROR:", loading_error)


class ReviewRequest(BaseModel):
    review: str = Field(min_length=1, max_length=10000)


@app.get("/")
def home():
    return {
        "message": "Sentiment Analysis API is running",
        "models_ready": models_ready
    }


@app.get("/health")
def health():
    return {
        "status": "ready" if models_ready else "not ready",
        "error": loading_error
    }


@app.post("/predict")
def predict(request: ReviewRequest):

    if not models_ready:
        raise HTTPException(
            status_code=503,
            detail="Models are not ready. Check the server logs."
        )

    review = request.review.strip()

    if not review:
        raise HTTPException(
            status_code=400,
            detail="Please enter a movie review."
        )

    try:
        # Linear SVM
        svm_prediction = svm_model.predict([review])[0]

        # Naive Bayes
        nb_prediction = nb_model.predict([review])[0]
        nb_confidence = None

        if hasattr(nb_model, "predict_proba"):
            nb_confidence = float(
                np.max(nb_model.predict_proba([review])[0]) * 100
            )

        # LSTM
        sequence = lstm_tokenizer.texts_to_sequences([review])
        padded = pad_sequences(sequence, maxlen=250)

        lstm_probabilities = lstm_model.predict(
            padded, verbose=0
        )[0]

        lstm_prediction = int(np.argmax(lstm_probabilities))

        # BERT
        inputs = bert_tokenizer(
            review,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )

        with torch.inference_mode():
            outputs = bert_model(**inputs)
            bert_probabilities = torch.softmax(
                outputs.logits, dim=1
            )[0]

        bert_prediction = int(torch.argmax(bert_probabilities))
        bert_confidence = float(torch.max(bert_probabilities)) * 100

        return {
            "review": review,
            "predictions": {
                "Linear SVM": {
                    "sentiment": get_sentiment(svm_prediction)
                },
                "Naive Bayes": {
                    "sentiment": get_sentiment(nb_prediction),
                    "confidence": nb_confidence
                },
                "LSTM": {
                    "sentiment": get_sentiment(lstm_prediction),
                    "confidence": float(
                        np.max(lstm_probabilities)
                    ) * 100
                },
                "BERT": {
                    "sentiment": get_sentiment(bert_prediction),
                    "confidence": bert_confidence
                }
            }
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
