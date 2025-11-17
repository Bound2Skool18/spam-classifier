import tensorflow as tf

# Path to the SavedModel folder
saved_model_dir = "spam_classifier_savedmodel"

# Load the SavedModel (optional, not strictly needed for conversion)
_ = tf.saved_model.load(saved_model_dir)

# TFLite converter
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

# Optional optimizations (make model smaller + faster)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Allow usage of select TensorFlow ops (for LSTM/Text ops) and keep tensor list ops
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS,
]
converter._experimental_lower_tensor_list_ops = False

# Convert to TFLite
tflite_model = converter.convert()

# Save TFLite model
with open("spam_classifier.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model created: spam_classifier.tflite")
