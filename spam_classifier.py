import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
    accuracy_score,
)

# ---------------------------------------------------------------------------
# Reproducibility: set seeds (can be overridden via env SEED)
# ---------------------------------------------------------------------------
SEED = int(os.environ.get("SEED", 42))
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1. Load the CSV
data = pd.read_csv("emails.csv")

# 2. Convert labels: ham = 0, spam = 1
data["label_num"] = data["label"].map({"ham": 0, "spam": 1})

# 3. Extract text + labels
texts = data["text"].astype(str).values
labels = data["label_num"].values

# 4. Split the data (80% training, 20% validation)
X_train, X_val, y_train, y_val = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# 5. Create TextVectorization
max_tokens = 20000  # vocabulary size
max_length = 200  # max number of words per email

vectorizer = layers.TextVectorization(
    max_tokens=max_tokens, output_mode="int", output_sequence_length=max_length
)

# 6. Adapt vectorizer on training text
train_text_ds = tf.data.Dataset.from_tensor_slices(X_train).batch(32)
vectorizer.adapt(train_text_ds)

print("Vectorizer is ready!")


# 7. Build the model
embedding_dim = 64

model = models.Sequential(
    [
        vectorizer,  # turns text into integer sequences
        layers.Embedding(
            input_dim=max_tokens, output_dim=embedding_dim, mask_zero=True
        ),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),  # output spam probability
    ]
)

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"],
)

model.summary()

# 8. Prepare tf.data pipelines for training
batch_size = 32

train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(10000)
    .batch(batch_size)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(batch_size)
    .prefetch(tf.data.AUTOTUNE)
)

# 9. Train the model
EPOCHS = int(os.environ.get("EPOCHS", 5))
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# 10. Test the model on custom messages
test_emails = [
    "Congratulations! You have won a free cruise. Click here to claim your prize now!",
    "Hey, just checking if you're still coming to the meeting tomorrow.",
    "Get $1000 cash deposited to your account instantly by clicking this link.",
    "I sent the homework notes, let me know if you got them.",
]

# Pass raw Python list (or tf.constant) directly; avoid forcing a NumPy string dtype.
predictions = model.predict(tf.constant(test_emails))

for email, prob in zip(test_emails, predictions):
    label = "SPAM" if prob[0] > 0.5 else "NOT SPAM"
    print("\nEmail:", email)
    print("Prediction:", label, f"(probability: {prob[0]:.4f})")

# Evaluation on validation set
val_probs = model.predict(X_val, batch_size=32)
val_preds = (val_probs.flatten() >= 0.5).astype(int)

acc = accuracy_score(y_val, val_preds)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_val, val_preds, average="binary"
)
print("\nValidation Metrics:")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_val, val_preds, target_names=["ham", "spam"]))

"""Training and evaluation script for spam classifier.
Saves model in Keras format (.keras), exports a SavedModel directory,
and writes the TextVectorization vocabulary to a text file for reuse.
"""

# Save model in native Keras format (recommended)
model.save("spam_classifier_model.keras")

# Export SavedModel (for TF Serving / TFLite conversion)
model.export("spam_classifier_savedmodel")

# Persist vocabulary for possible external preprocessing reuse
vocab = vectorizer.get_vocabulary()
with open("vectorizer_vocabulary.txt", "w", encoding="utf-8") as vocab_file:
    vocab_file.write("\n".join(vocab))

print(
    "\nArtifacts saved: spam_classifier_model.keras, spam_classifier_savedmodel/, vectorizer_vocabulary.txt"
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
