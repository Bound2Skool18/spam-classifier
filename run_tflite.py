import numpy as np
import tensorflow as tf


# Try to load with Flex delegate to support SELECT_TF_OPS
def _create_interpreter(model_path: str) -> tf.lite.Interpreter:
    try:
        flex_delegate = tf.lite.experimental.load_delegate(
            "libtensorflowlite_flex.dylib"
        )
        print("Loaded Flex delegate (SELECT_TF_OPS enabled).")
        return tf.lite.Interpreter(
            model_path=model_path, experimental_delegates=[flex_delegate]
        )
    except Exception as e:
        print("Warning: Could not load Flex delegate:", e)
        print("Falling back to default interpreter; SELECT_TF_OPS may fail.")
        return tf.lite.Interpreter(model_path=model_path)


interpreter = _create_interpreter("spam_classifier.tflite")
interpreter.allocate_tensors()

# Get input & output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def predict(email_text: str):
    # TFLite expects input as a numpy array of dtype bytes (tf.string)
    # Encode to UTF-8 bytes for compatibility with NumPy>=2
    input_data = np.array([email_text.encode("utf-8")], dtype=np.bytes_)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])[0][0]
    label = "SPAM" if output > 0.5 else "NOT SPAM"
    return label, float(output)


# Test emails
tests = [
    "Claim your free cash prize now!",
    "Are we still on for the meeting today?",
]

for email in tests:
    lbl, prob = predict(email)
    print(f"\nEmail: {email}")
    print(f"Prediction: {lbl} (prob={prob:.4f})")
