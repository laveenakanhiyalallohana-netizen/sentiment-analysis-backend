
import os
import pickle
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import spaces
import gradio as gr
import numpy as np
import joblib
import tensorflow as tf
import torch

from huggingface_hub import hf_hub_download
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

MODEL_REPO = "Laveenapohani/sentiment-svm"

print("Starting AI Sentiment Analysis Backend...")


# Keep TensorFlow on CPU.
try:
    tf.config.set_visible_devices([], "GPU")
except RuntimeError:
    pass


# ==========================================
# 2. LOAD SVM MODEL
# ==========================================

print("Loading Linear SVM...")

svm_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="svm_model.joblib"
)

svm_model = joblib.load(svm_path)

print("Linear SVM loaded successfully.")


# ==========================================
# 3. LOAD NAIVE BAYES MODEL
# ==========================================

print("Loading Naive Bayes...")

nb_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="nb_model.joblib"
)

nb_model = joblib.load(nb_path)

print("Naive Bayes loaded successfully.")


# ==========================================
# 4. LOAD LSTM MODEL AND TOKENIZER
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

with open(tokenizer_path, "rb") as file:
    lstm_tokenizer = pickle.load(file)

print("LSTM loaded successfully.")


# ==========================================
# 5. LOAD BERT MODEL AND TOKENIZER
# ==========================================

print("Loading BERT tokenizer...")

bert_tokenizer = AutoTokenizer.from_pretrained(
    MODEL_REPO
)

print("Loading BERT model...")

bert_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_REPO
)

# IMPORTANT:
# ZeroGPU requires the model to be placed
# on CUDA at module initialization level.

bert_model.to("cuda")
bert_model.eval()

print("BERT loaded successfully.")
print("All four models are ready!")


# ==========================================
# 6. SENTIMENT LABEL FUNCTION
# ==========================================

def get_sentiment(prediction):
    return "Positive" if int(prediction) == 1 else "Negative"


# ==========================================
# 7. BERT GPU PREDICTION FUNCTION
# ==========================================

@spaces.GPU(duration=45)
def predict_bert(review):

    inputs = bert_tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    # Move tokenized inputs to the same device
    # as the BERT model.

    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = bert_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    prediction = int(torch.argmax(probabilities))

    confidence = float(
        torch.max(probabilities).item() * 100
    )

    return {
        "sentiment": get_sentiment(prediction),
        "confidence": confidence
    }


# ==========================================
# 8. MAIN SENTIMENT PREDICTION FUNCTION
# ==========================================

def predict_review(review):

    if not review or not review.strip():
        raise gr.Error("Please enter a movie review.")

    review = review.strip()

    if len(review) > 10000:
        raise gr.Error(
            "Review is too long. Maximum length is 10,000 characters."
        )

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

    nb_probabilities = nb_model.predict_proba(
        [review]
    )[0]

    nb_confidence = float(
        np.max(nb_probabilities) * 100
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

    padded_sequence = pad_sequences(
        sequence,
        maxlen=250
    )

    # Run LSTM on CPU.
    with tf.device("/CPU:0"):

        lstm_output = lstm_model.predict(
            padded_sequence,
            verbose=0
        )

    lstm_probabilities = np.asarray(
        lstm_output[0]
    ).reshape(-1)

    # Support both sigmoid and softmax outputs.
    if lstm_probabilities.size == 1:

        positive_probability = float(
            np.clip(lstm_probabilities[0], 0, 1)
        )

        lstm_prediction = int(
            positive_probability >= 0.5
        )

        lstm_confidence = max(
            positive_probability,
            1 - positive_probability
        ) * 100

    else:

        lstm_prediction = int(
            np.argmax(lstm_probabilities)
        )

        lstm_confidence = float(
            np.max(lstm_probabilities) * 100
        )

    lstm_result = {
        "sentiment": get_sentiment(lstm_prediction),
        "confidence": float(lstm_confidence)
    }


    # --------------------------------------
    # BERT
    # --------------------------------------

    # This calls the separately decorated GPU function.
    bert_result = predict_bert(review)


    # --------------------------------------
    # FINAL JSON RESPONSE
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

    print("Prediction completed successfully.")

    return response


# ==========================================
# 9. GRADIO USER INTERFACE
# ==========================================

with gr.Blocks(
    title="AI Sentiment Analysis",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # ✦ AI Sentiment Analysis

        Compare four machine learning and deep learning models
        for movie review sentiment classification.

        **Models:** Linear SVM · Naive Bayes · LSTM · BERT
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
        label="Live Prediction Results"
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
# 10. LAUNCH GRADIO APPLICATION
# ==========================================

demo.queue()

if __name__ == "__main__":
    demo.launch()
