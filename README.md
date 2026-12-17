# CineSense – Movie Review Classification Using LSTM

## Project Information

- **Name:** Shreya B
- **USN:** 4PS24CI042
- **Subject:** Deep Learning Lab
- **Project:** Movie Review Classification Using LSTM

## Overview

CineSense is a deep learning-based sentiment analysis application that classifies English movie reviews into positive and negative sentiments using a Long Short-Term Memory (LSTM) neural network.

The application provides sentiment predictions, model confidence scores and performance visualizations through an interactive Streamlit interface.

## Objectives

- Collect labeled movie reviews.
- Perform tokenization and text preprocessing.
- Build and train an LSTM classification model.
- Evaluate the model using accuracy, precision, recall and F1-score.
- Develop an interactive sentiment analysis application.

## Dataset

The project uses the IMDb Movie Reviews dataset available through TensorFlow Keras.

| Parameter | Value |
|---|---:|
| Total reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Training reviews | 20,000 |
| Validation reviews | 5,000 |
| Testing reviews | 25,000 |

## Model Architecture

- Input sequence: 200 tokens
- Embedding layer: 64 dimensions
- LSTM layer: 64 units
- Dropout: 20%
- Dense output layer: 1 neuron
- Activation: Sigmoid
- Optimizer: Adam
- Loss function: Binary cross-entropy
- Epochs: 5
- Batch size: 64
- Total trainable parameters: 673,089

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 93.87% |
| Validation Accuracy | 86.64% |
| Testing Accuracy | 85.94% |
| Precision | 86.84% |
| Recall | 84.71% |
| F1-Score | 85.77% |
| Test Loss | 0.3912 |

Precision, recall and F1-score are calculated using positive sentiment as the target class.

## Application Features

- Movie review sentiment classification
- Optional movie title
- Positive and negative sentiment scores
- Model confidence indicator
- Interactive sample reviews
- Model performance dashboard
- Accuracy and loss graphs
- Confusion matrix
- Project and model information

## Technologies Used

- Python
- TensorFlow
- Keras
- LSTM
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- HTML and CSS

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

## Running the Application

```powershell
python -m streamlit run app.py
```

Open the local address displayed in the terminal.

The trained model and evaluation results are included in the project. Retraining is not required to launch the application.

## Model Training

To train the model again:

```powershell
python train_model.py
```

## Model Evaluation

```powershell
python evaluate_model.py
```

## Generate Performance Graphs

```powershell
python visualize_results.py
```

## Limitations

- Designed primarily for English movie reviews.
- Supports only positive and negative classification.
- Sarcastic and mixed reviews may be classified incorrectly.
- Unfamiliar vocabulary and tokenization differences may affect predictions.
- Some overfitting is observed during training.
- Confidence scores do not guarantee prediction correctness.

## Conclusion

CineSense demonstrates the application of LSTM networks in natural language processing and sentiment classification. The trained model achieved a test accuracy of 85.94% on 25,000 IMDb movie reviews. The Streamlit interface allows users to interact with the trained model and explore its evaluation results.