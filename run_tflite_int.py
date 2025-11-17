import numpy as np
import tensorflow as tf

# Load vocabulary produced earlier
with open("vectorizer_vocabulary.txt", "r", encoding="utf-8") as f:
    vocab = [line.strip() for line in f if line.strip()]

# Map token -> id (TextVectorization reserves 0 for padding, 1 for OOV by default)
# The saved vocabulary list starts with "" (padding) and "[UNK]" as first two entries typically.
word_index = {token: i for i, token in enumerate(vocab)}

MAX_LEN = 200  # must match training

# Simple whitespace + punctuation normalization similar to vectorizer (lowercase)
import re

punct_regex = re.compile(r"[!\"#$%&()\*\+,\-\./:;<=>?@\[\\\]^_`{|}~']")


def tokenize(email: str):
    import numpy as np
    import tensorflow as tf
    import re

    tokens = email.split()
    ids = []
    for t in tokens[:MAX_LEN]:
        ids.append(word_index.get(t, 1))  # 1 is OOV
    # Pad
    while len(ids) < MAX_LEN:
        ids.append(0)
    return np.array(ids, dtype=np.int32)


# Load TFLite int model (contains only embedding+LSTM stack)
interpreter = tf.lite.Interpreter(model_path="spam_classifier_int.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def predict(email: str):
    arr = tokenize(email)
    arr = np.expand_dims(arr, 0)  # batch dimension
    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    prob = interpreter.get_tensor(output_details[0]["index"])[0][0]
    label = "SPAM" if prob > 0.5 else "NOT SPAM"
    return label, float(prob)


# Tests
samples = [
    "Claim your free cash prize now!",
    "Are we still on for the meeting today?",
]

for s in samples:
    lbl, p = predict(s)
    print(f"Email: {s}\nPrediction: {lbl} (prob={p:.4f})\n")
