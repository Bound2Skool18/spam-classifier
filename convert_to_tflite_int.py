import tensorflow as tf

saved_model_dir = "spam_classifier_int_savedmodel"

# Converter configured to use only builtin TFLite ops if possible
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
# Keep this to avoid tensor list lowering issues around LSTM
converter._experimental_lower_tensor_list_ops = False

# Convert and save
model_buf = converter.convert()
with open("spam_classifier_int.tflite", "wb") as f:
    f.write(model_buf)

print("TFLite int-input model created: spam_classifier_int.tflite")
