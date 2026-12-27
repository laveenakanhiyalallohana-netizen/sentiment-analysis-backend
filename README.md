
# AI Sentiment Analysis Backend

## 1. Project Overview

This project compares four machine learning and deep learning models for movie review sentiment classification.

The system analyzes movie reviews and classifies them into two categories: Positive and Negative.

A FastAPI backend receives movie reviews and returns predictions from all four trained models. A Three.js frontend provides an interactive dashboard to display the prediction results and compare model performance.

## 2. Models Used

The project implements four approaches:

1. Linear Support Vector Machine (SVM)
2. Multinomial Naive Bayes
3. Long Short-Term Memory (LSTM)
4. BERT (bert-base-uncased)

## 3. Dataset

**Dataset:** IMDb Movie Reviews Dataset

**Source:** https://huggingface.co/datasets/stanfordnlp/imdb

Dataset information:

- Total reviews: 50,000
- Original training samples: 25,000
- Original testing samples: 25,000
- Training samples used: 17,500
- Validation samples: 7,500
- Testing samples: 25,000

All four models were evaluated on the same 25,000 test reviews.

Labels:
- 0 = Negative
- 1 = Positive

## 4. Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Linear SVM | 87.392% | 87.657% | 87.040% | 87.347% |
| Naive Bayes | 84.916% | 86.972% | 82.136% | 84.485% |
| LSTM | 85.712% | 88.750% | 81.792% | 85.129% |
| BERT | 90.784% | 94.346% | 86.768% | 90.398% |

**Key Finding:**

BERT achieved the highest accuracy (90.784%) and F1 score (90.398%) among the four implemented models.

## 5. Training Time Comparison

| Model | Training Time |
|---|---:|
| Linear SVM | 20.01 seconds |
| Naive Bayes | 18.37 seconds |
| LSTM | 232.84 seconds |
| BERT | 1532.13 seconds |

## 6. Model Size Comparison

| Model | Model Size |
|---|---:|
| Linear SVM | 2.27 MB |
| Naive Bayes | 3.42 MB |
| LSTM | 12.18 MB |
| BERT | 418.35 MB |

These sizes are the locally measured saved model sizes.

## 7. Inference Time Comparison

| Model | Average Inference Time |
|---|---:|
| Linear SVM | 1.811 ms/review |
| Naive Bayes | 1.159 ms/review |
| LSTM | 2.543 ms/review |
| BERT | 13.201 ms/review |

**Note:** SVM, Naive Bayes and LSTM timings were measured using 100 reviews, whereas BERT timing was measured on the full test dataset using a GPU. Therefore, these measurements are not directly comparable.

## 8. Technologies Used

- Python
- FastAPI
- Uvicorn
- TensorFlow
- PyTorch
- Scikit-learn
- Hugging Face Transformers
- Hugging Face Hub
- NumPy
- HTML
- CSS
- JavaScript
- Three.js

## 9. Hugging Face Model Repository

All trained models and tokenizer files are hosted on Hugging Face.

Model Repository:

https://huggingface.co/Laveenapohani/sentiment-svm

The repository contains:

- svm_model.joblib
- nb_model.joblib
- lstm_model.keras
- lstm_tokenizer.pkl
- BERT model configuration and weights
- BERT tokenizer files

## 10. API Endpoints

The FastAPI backend provides the following endpoints.

### Health Check

**Method:** GET

**Endpoint:** `/health`

Checks whether all four models have loaded successfully.

### Sentiment Prediction

**Method:** POST

**Endpoint:** `/predict`

Example request:

```json
{
  "review": "This movie was amazing and enjoyable!"
}
```

The API returns:
- Original movie review
- Linear SVM prediction
- Naive Bayes prediction and confidence
- LSTM prediction and confidence
- BERT prediction and confidence

### API Documentation

When the backend is running, interactive API documentation is available at:

http://localhost:8000/docs

## 11. Installation and Setup

Clone the GitHub repository:

```bash
git clone https://github.com/laveenakanhiyalallohana-netizen/sentiment-analysis-backend.git
```

Open the project directory:

```bash
cd sentiment-analysis-backend
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

The backend downloads the trained models from the Hugging Face repository when the application starts.

## 12. Three.js Frontend

The interactive frontend is hosted on Hugging Face Spaces.

Frontend URL:

https://huggingface.co/spaces/Laveenapohani/sentiment-analysis-comparison

The frontend provides:

- Movie review input
- Live API integration
- Predictions from four models
- Model performance comparison
- Three.js 3D visualization
- Interactive mouse rotation and zoom
- Loading states and error handling

## 13. Project Objective

The objective of this project is to compare machine learning and deep learning approaches for movie review sentiment classification.

The project evaluates predictive performance, model size, training time and inference time using a common test dataset.

The final system combines trained machine learning models, a Python API and an interactive Three.js frontend.
