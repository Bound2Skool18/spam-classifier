import tensorflow as tf

"""Simple script to load the trained spam classifier and run sample predictions."""

# Load the saved Keras model which already includes the TextVectorization layer
model = tf.keras.models.load_model("spam_classifier_model.keras")

sample_emails = [
    "Free entry in a weekly contest! Reply now to claim your reward.",
    "Don't forget our lunch meeting at 12pm.",
]

# Wrap list in tf.constant so Keras data adapter recognizes text input
preds = model.predict(tf.constant(sample_emails))
for email, prob in zip(sample_emails, preds):
    label = "SPAM" if prob[0] > 0.5 else "NOT SPAM"
    print("Email:", email)
    print("Prediction:", label, f"(probability: {prob[0]:.4f})\n")
