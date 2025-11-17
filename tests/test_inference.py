import os
import sys
import json
from pathlib import Path

# Add project root to sys.path for module imports (avoid chdir side effects)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import predict_spam, predict_spam_batch  # noqa: E402


def test_single_prediction_format():
    result = predict_spam("Free entry win cash now")
    assert set(result.keys()) == {"label", "spam_score"}
    assert result["label"] in {"spam", "ham"}
    assert 0.0 <= result["spam_score"] <= 1.0


def test_batch_prediction_length():
    samples = ["hello there", "claim prize", "are we meeting"]
    results = predict_spam_batch(samples)
    assert len(results) == len(samples)
    for r in results:
        assert 0.0 <= r["spam_score"] <= 1.0


if __name__ == "__main__":
    # Lightweight manual run without pytest
    test_single_prediction_format()
    test_batch_prediction_length()
    print(json.dumps(predict_spam("Congratulations you won!"), indent=2))
    print("Tests passed.")
