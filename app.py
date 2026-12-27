import gradio as gr
import spaces
import joblib
import pickle
import numpy as np
import tensorflow as tf
import torch

from huggingface_hub import hf_hub_download
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

MODEL_REPO = "Laveenapohani/sentiment-svm"

print("Loading SVM...")
svm_model = joblib.load(
    hf_hub_download(MODEL_REPO, "svm_model.joblib")
)

print("Loading Naive Bayes...")
nb_model = joblib.load(
    hf_hub_download(MODEL_REPO, "nb_model.joblib")
)

print("Loading LSTM...")
lstm_model = tf.keras.models.load_model(
    hf_hub_download(MODEL_REPO, "lstm_model.keras"),
    compile=False
)

with open(
    hf_hub_download(MODEL_REPO, "lstm_tokenizer.pkl"), "rb"
) as f:
    lstm_tokenizer = pickle.load(f)

print("Loading BERT...")
bert_tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)

bert_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_REPO
)

bert_model.to("cuda")
bert_model.eval()

print("All four models loaded!")


def get_sentiment(prediction):
    return "Positive" if int(prediction) == 1 else "Negative"


@spaces.GPU(duration=30)
def predict_bert(review):

    inputs = bert_tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.inference_mode():
        outputs = bert_model(**inputs)
        probabilities = torch.softmax(
            outputs.logits, dim=1
        )[0]

    prediction = int(torch.argmax(probabilities))

    return {
        "sentiment": get_sentiment(prediction),
        "confidence": float(torch.max(probabilities)) * 100
    }


def predict_review(review):

    if not review or not review.strip():
        raise gr.Error("Please enter a movie review.")

    review = review.strip()

    print("Predicting sentiment...")

    svm_prediction = svm_model.predict([review])[0]

    nb_prediction = nb_model.predict([review])[0]

    nb_confidence = float(
        np.max(nb_model.predict_proba([review])[0])
    ) * 100

    sequence = lstm_tokenizer.texts_to_sequences([review])
    padded = pad_sequences(sequence, maxlen=250)

    lstm_probabilities = lstm_model.predict(
        padded, verbose=0
    )[0]

    lstm_prediction = int(np.argmax(lstm_probabilities))

    bert_result = predict_bert(review)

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
            "BERT": bert_result
        }
    }


with gr.Blocks(title="Sentiment Analysis API") as demo:

    gr.Markdown("# AI Sentiment Analysis")
    gr.Markdown(
        "Compare four machine learning and deep learning models."
    )

    review_input = gr.Textbox(
        label="Enter Movie Review",
        placeholder="Write your movie review...",
        lines=4
    )

    submit = gr.Button("Analyze Review")

    output = gr.JSON(label="Four Model Predictions")

    submit.click(
        fn=predict_review,
        inputs=review_input,
        outputs=output,
        api_name="predict"
    )

demo.queue()

if __name__ == "__main__":
    demo.launch()
