# Movie Review Classification Using LSTM
# Model Performance Visualization
# Name: Shreya B
# USN: 4PS24CI042

import os
import json
import matplotlib.pyplot as plt

# Step 1: Load training history

with open("results/training_history.json", "r") as file:
    history = json.load(file)

epochs = range(1, len(history["accuracy"]) + 1)

os.makedirs("results", exist_ok=True)

# Step 2: Training and validation accuracy graph

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    history["val_accuracy"],
    marker="s",
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(list(epochs))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/accuracy_graph.png",
    dpi=150
)

plt.close()

print("Accuracy graph saved successfully!")

# Step 3: Training and validation loss graph

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    history["val_loss"],
    marker="s",
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(list(epochs))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/loss_graph.png",
    dpi=150
)

plt.close()

print("Loss graph saved successfully!")

print("\nAll performance graphs generated successfully!")