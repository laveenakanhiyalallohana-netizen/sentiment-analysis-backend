
import os
import pickle

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Import spaces before torch for ZeroGPU compatibility
import spaces
import torch
import gradio as gr
import numpy as np
import joblib
import tensorflow as tf

from huggingface_hub import hf_hub_download
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_REPO = "Laveenapohani/sentiment-svm"

print("Starting Sentiment Analysis application...")


# Keep TensorFlow on CPU.
try:
    tf.config.set_visible_devices([], "GPU")
except (RuntimeError, ValueError):
    pass


# ==========================================
# LOAD SVM
# ==========================================

print("Loading Linear SVM...")

svm_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="svm_model.joblib"
)

svm_model = joblib.load(svm_path)

print("SVM loaded successfully!")


# ==========================================
# LOAD NAIVE BAYES
# ==========================================

print("Loading Naive Bayes...")

nb_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="nb_model.joblib"
)

nb_model = joblib.load(nb_path)

print("Naive Bayes loaded successfully!")


# ==========================================
# LOAD LSTM
# ==========================================

print("Loading LSTM...")

lstm_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="lstm_model.keras"
)

lstm_model = tf.keras.models.load_model(
    lstm_path,
    compile=False
)

tokenizer_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="lstm_tokenizer.pkl"
)

with open(tokenizer_path, "rb") as f:
    lstm_tokenizer = pickle.load(f)

print("LSTM loaded successfully!")


# ==========================================
# LOAD BERT
# ==========================================

print("Loading BERT tokenizer...")

bert_tokenizer = AutoTokenizer.from_pretrained(
    MODEL_REPO
)

print("Loading BERT model...")

bert_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_REPO
)

# Important:
# ZeroGPU requires CUDA model placement
# at module level, outside the GPU function.

bert_model.to("cuda")
bert_model.eval()

print("BERT loaded successfully!")

print("All four models loaded successfully!")


# ==========================================
# SENTIMENT LABEL
# ==========================================

def get_sentiment(prediction):

    return (
        "Positive"
        if int(prediction) == 1
        else "Negative"
    )


# ==========================================
# MAIN PREDICTION FUNCTION
# ==========================================

# The Gradio event handler itself must
# be decorated with spaces.GPU.

@spaces.GPU(duration=30)
def predict_review(review):

    if not review or not review.strip():
        raise gr.Error("Please enter a movie review.")

    review = review.strip()

    if len(review) > 10000:
        raise gr.Error("Review is too long. Maximum 10,000 characters.")

    print("Analyzing movie review...")

    # --------------------------------------
    # LINEAR SVM
    # --------------------------------------

    svm_prediction = svm_model.predict(
        [review]
    )[0]

    svm_result = {
        "sentiment": get_sentiment(svm_prediction)
    }


    # --------------------------------------
    # NAIVE BAYES
    # --------------------------------------

    nb_prediction = nb_model.predict(
        [review]
    )[0]

    nb_confidence = float(
        np.max(
            nb_model.predict_proba([review])[0]
        ) * 100
    )

    nb_result = {
        "sentiment": get_sentiment(nb_prediction),
        "confidence": nb_confidence
    }


    # --------------------------------------
    # LSTM
    # --------------------------------------

    sequence = lstm_tokenizer.texts_to_sequences(
        [review]
    )

    padded = pad_sequences(
        sequence,
        maxlen=250
    )

    with tf.device("/CPU:0"):

        lstm_probabilities = lstm_model.predict(
            padded,
            verbose=0
        )[0]

    lstm_prediction = int(
        np.argmax(lstm_probabilities)
    )

    lstm_result = {
        "sentiment": get_sentiment(lstm_prediction),
        "confidence": float(
            np.max(lstm_probabilities) * 100
        )
    }


    # --------------------------------------
    # BERT
    # --------------------------------------

    inputs = bert_tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    # Move inputs to the same GPU as the model.
    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = bert_model(**inputs)

        bert_probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    bert_prediction = int(
        torch.argmax(bert_probabilities)
    )

    bert_confidence = float(
        torch.max(bert_probabilities).item() * 100
    )

    bert_result = {
        "sentiment": get_sentiment(bert_prediction),
        "confidence": bert_confidence
    }


    # --------------------------------------
    # FINAL RESPONSE
    # --------------------------------------

    response = {
        "review": review,

        "predictions": {

            "Linear SVM": svm_result,

            "Naive Bayes": nb_result,

            "LSTM": lstm_result,

            "BERT": bert_result

        }
    }

    print("Prediction completed successfully!")

    return response


# ==========================================
# GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="AI Sentiment Analysis",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # ✦ AI Sentiment Analysis

        Compare four machine learning and
        deep learning models for movie reviews.

        **Models:** SVM · Naive Bayes · LSTM · BERT
        """
    )

    review_input = gr.Textbox(
        label="Enter Your Movie Review",
        placeholder="Write your movie review here...",
        lines=5,
        max_lines=10
    )

    analyze_button = gr.Button(
        "Analyze Review",
        variant="primary"
    )

    prediction_output = gr.JSON(
        label="Live Predictions"
    )

    analyze_button.click(
        fn=predict_review,
        inputs=review_input,
        outputs=prediction_output,
        api_name="predict"
    )

    gr.Markdown(
        """
        ---
        AI Sentiment Analysis Research Project · 2026
        """
    )


# ==========================================
# LAUNCH APPLICATION
# ==========================================

demo.queue()

if __name__ == "__main__":
    demo.launch()
