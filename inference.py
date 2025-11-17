from __future__ import annotations
import threading
from typing import List, Dict
import numpy as np
import os
import pathlib

_MODEL_PATH = os.environ.get("SPAM_MODEL_PATH", "spam_classifier_model.keras")
_model = None
_model_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    import tensorflow as tf  # defer import for clearer errors
                except Exception as e:
                    raise RuntimeError(
                        "TensorFlow failed to import. Make sure you are using the project's virtual environment (source .venv/bin/activate) or run with .venv/bin/python. Original error: "
                        + repr(e)
                    )
                if not pathlib.Path(_MODEL_PATH).exists():
                    raise FileNotFoundError(
                        f"Model file '{_MODEL_PATH}' not found. Train via spam_classifier.py or set SPAM_MODEL_PATH."
                    )
                _model = tf.keras.models.load_model(_MODEL_PATH)
    return _model


def predict_spam(text: str, threshold: float = 0.5) -> Dict[str, float | str]:
    """
    Returns: {"label": "spam" | "ham", "spam_score": float}
    """
    model = _get_model()
    # Use tf.constant to avoid numpy string dtype issues
    import tensorflow as tf

    preds = model.predict(tf.constant([text]), verbose=0)
    p = preds[0]
    if np.ndim(p) == 0:
        prob_spam = float(p)
    elif np.shape(p)[-1] == 1:
        prob_spam = float(p[0])
    else:
        # Softmax with 2 classes; take the spam class probability
        spam_idx = int(np.argmax(p))
        prob_spam = float(p[spam_idx])
    label = "spam" if prob_spam >= threshold else "ham"
    return {"label": label, "spam_score": prob_spam}


def predict_spam_batch(
    texts: List[str], threshold: float = 0.5
) -> List[Dict[str, float | str]]:
    model = _get_model()
    import tensorflow as tf

    preds = model.predict(tf.constant(list(texts)), verbose=0)
    out: List[Dict[str, float | str]] = []
    for i in range(len(texts)):
        p = preds[i]
        if np.ndim(p) == 0:
            prob_spam = float(p)
        elif np.shape(p)[-1] == 1:
            prob_spam = float(p[0])
        else:
            spam_idx = int(np.argmax(p))
            prob_spam = float(p[spam_idx])
        label = "spam" if prob_spam >= threshold else "ham"
        out.append({"label": label, "spam_score": prob_spam})
    return out


if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser()
    parser.add_argument("text", help="message to classify")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    # Optional environment hint if not in venv
    if not os.environ.get("VIRTUAL_ENV"):
        print(
            "[hint] You're not in the project venv. If import fails, run: source .venv/bin/activate",
            flush=True,
        )
    res = predict_spam(args.text, threshold=args.threshold)
    print(json.dumps(res, indent=2))
