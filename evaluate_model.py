# Movie Review Classification Using LSTM
# Model Evaluation
# Name: Shreya B
# USN: 4PS24CI042

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Step 1: Define parameters

VOCAB_SIZE = 10000
MAX_LENGTH = 200
BATCH_SIZE = 64

# Step 2: Load the test dataset

print("\nLoading IMDb test dataset...")

(_, _), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LENGTH,
    padding="pre",
    truncating="pre"
)

print("Testing reviews:", len(X_test))

# Step 3: Load trained model

print("\nLoading trained LSTM model...")

model = tf.keras.models.load_model(
    "model/sentiment_model.keras"
)

print("Model loaded successfully!")

# Step 4: Evaluate model

print("\n--- Model Evaluation ---")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

# Step 5: Generate predictions

print("\nGenerating predictions...")

y_prob = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

# Step 6: Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Final Evaluation Results ---")

print(f"Test Loss : {test_loss:.4f}")
print(f"Accuracy  : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision : {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall    : {recall:.4f} ({recall * 100:.2f}%)")
print(f"F1-Score  : {f1:.4f} ({f1 * 100:.2f}%)")

# Step 7: Classification report

print("\n--- Classification Report ---")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

# Step 8: Confusion matrix

cm = confusion_matrix(y_test, y_pred)

print("\n--- Confusion Matrix ---")
print(cm)

# Step 9: Save evaluation metrics

os.makedirs("results", exist_ok=True)

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "test_loss": float(test_loss),
    "total_test_reviews": len(y_test),
    "confusion_matrix": cm.tolist()
}

with open("results/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nEvaluation metrics saved successfully!")

# Step 10: Save confusion matrix graph

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues")

plt.title("LSTM Movie Review Classification")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=150
)

plt.close()

print("Confusion matrix saved successfully!")

print("\nModel evaluation completed successfully!")