import tensorflow as tf
from tensorflow.keras import layers, models

# Load the trained Keras model that includes the TextVectorization layer
base_model = tf.keras.models.load_model("spam_classifier_model.keras")

# Separate out the TextVectorization layer and the subsequent layers
text_vec = None
subsequent_layers = []
for lyr in base_model.layers:
    if isinstance(lyr, layers.TextVectorization):
        text_vec = lyr
    else:
        subsequent_layers.append(lyr)

if text_vec is None:
    raise RuntimeError("TextVectorization layer not found in the loaded model.")

# Determine the fixed sequence length from the vectorizer
cfg = text_vec.get_config()
max_length = int(cfg.get("output_sequence_length"))

# Build an int-input model using the same trained layers (weights are reused)
int_input = tf.keras.Input(shape=(max_length,), dtype=tf.int32, name="token_ids")
net = int_input
for lyr in subsequent_layers:
    net = lyr(net)

int_model = models.Model(int_input, net, name="spam_classifier_int")

# Save artifacts
int_model.save("spam_classifier_int_model.keras")
int_model.export("spam_classifier_int_savedmodel")

print(
    "Exported int-input model: spam_classifier_int_model.keras and spam_classifier_int_savedmodel/"
)
