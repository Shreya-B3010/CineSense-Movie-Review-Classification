# Movie Review Classification Using LSTM
# Name: Shreya B
# USN: 4PS24CI042

# Step 1: Import required libraries

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import json

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Step 2: Define parameters

VOCAB_SIZE = 10000
MAX_LENGTH = 200
EMBEDDING_DIM = 64
LSTM_UNITS = 64
EPOCHS = 5
BATCH_SIZE = 64

tf.keras.utils.set_random_seed(42)

# Step 3: Load IMDb dataset

print("\nLoading IMDb dataset...")

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

print("Dataset loaded successfully!")

# Step 4: Dataset exploration

print("\n--- Dataset Information ---")

print("Total reviews:", len(X_train) + len(X_test))
print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))

print("\n--- Training Label Distribution ---")

print("Positive reviews:", np.sum(y_train == 1))
print("Negative reviews:", np.sum(y_train == 0))

print("\n--- Testing Label Distribution ---")

print("Positive reviews:", np.sum(y_test == 1))
print("Negative reviews:", np.sum(y_test == 0))

print("\n--- Sample Encoded Review ---")

print(X_train[0][:50])
print("Original review length:", len(X_train[0]))
print("Label:", y_train[0])

# Step 5: Decode a sample review

word_index = imdb.get_word_index()

reverse_word_index = {
    value + 3: key
    for key, value in word_index.items()
}

reverse_word_index[0] = "<PAD>"
reverse_word_index[1] = "<START>"
reverse_word_index[2] = "<UNKNOWN>"

decoded_review = " ".join(
    reverse_word_index.get(i, "?")
    for i in X_train[0]
)

print("\n--- Decoded Sample Review ---")

print(decoded_review)

print("\nSentiment:",
      "Positive" if y_train[0] == 1 else "Negative")

print("\nDataset exploration completed successfully!")
# Step 6: Text preprocessing and sequence padding

print("\n--- Text Preprocessing ---")

print("Maximum sequence length:", MAX_LENGTH)

print("Sample review length before padding:",
      len(X_train[0]))

# Apply padding and truncation

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LENGTH,
    padding="pre",
    truncating="pre"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LENGTH,
    padding="pre",
    truncating="pre"
)

print("\n--- Preprocessed Dataset ---")

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("Training labels shape:", y_train.shape)
print("Testing labels shape:", y_test.shape)

print("Sample review length after preprocessing:",
      len(X_train[0]))

print("\nSample preprocessed review:")
print(X_train[0])

# Save word index for Streamlit application

os.makedirs("model", exist_ok=True)

with open("model/word_index.json", "w", encoding="utf-8") as file:
    json.dump(word_index, file)

print("\nWord index saved successfully!")
print("Text preprocessing completed successfully!")
# Step 7: Build the LSTM model

print("\n--- Building LSTM Model ---")

model = Sequential([
    Input(shape=(MAX_LENGTH,), dtype="int32"),

    Embedding(
    input_dim=VOCAB_SIZE,
    output_dim=EMBEDDING_DIM
),

    LSTM(LSTM_UNITS),

    Dropout(0.2),

    Dense(1, activation="sigmoid")
])

# Compile the model

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture

print("\n--- Model Summary ---")

model.summary()

print("\nLSTM model built successfully!")
print("Model compiled successfully!")
# Step 8: Train the LSTM model

print("\n--- Model Training ---")

print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Validation split: 20%")

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)

print("\nModel training completed successfully!")

# Save trained model

model.save("model/sentiment_model.keras")

print("Trained model saved successfully!")

# Save training history

os.makedirs("results", exist_ok=True)

with open("results/training_history.json", "w") as file:
    json.dump(history.history, file, indent=4)

print("Training history saved successfully!")

# Display final training results

print("\n--- Final Training Results ---")

print(f"Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Training Loss: {history.history['loss'][-1]:.4f}")

print(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Validation Loss: {history.history['val_loss'][-1]:.4f}")