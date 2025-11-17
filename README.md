# Spam Classifier (SMS/Email)

A TensorFlow-based spam/ham classifier using the classic SMS Spam Collection dataset (SMSSpamCollection). It trains a Bidirectional LSTM model on tokenized text via Keras `TextVectorization` and exposes a simple Python inference API.

## Features
- Text preprocessing with `TextVectorization` (integer sequences)
- Bidirectional LSTM + dense layers for classification
- Saved in native Keras format (`.keras`) and as a `SavedModel` for conversions
- JSON CLI inference (`python -m inference "message"`)
- Batch prediction helper

## Project Structure
```
spam_classifier.py            # Training + evaluation + artifact export
inference.py                  # Lazy-loading inference wrapper
convert_to_tflite.py          # (Original full model TFLite conversion; uses Select TF ops)
convert_to_tflite_int.py      # Attempted int-input conversion (BiLSTM requires Select ops)
export_int_model.py           # Builds int-token input model from trained Keras model
run_tflite.py                 # Inference with TFLite full model (requires flex delegate ops)
run_tflite_int.py             # Inference script for integer-token model (manual tokenization)
vectorizer_vocabulary.txt     # Persisted vocabulary from TextVectorization
SMSSpamCollection             # Raw dataset file
emails.csv                    # Converted CSV (label,text)
requirements.txt              # Pinned runtime dependencies
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install --upgrade pip
pip install -r requirements.txt
```

## Training
```bash
source .venv/bin/activate
python spam_classifier.py
```
Artifacts generated:
- `spam_classifier_model.keras`
- `spam_classifier_savedmodel/`
- `vectorizer_vocabulary.txt`

## Inference (Python API)
```python
from inference import predict_spam
print(predict_spam("Free entry in 2 a wkly comp to win cash"))
```
Output example:
```json
{"label": "spam", "spam_score": 0.99}
```

### CLI
```bash
source .venv/bin/activate
python -m inference "Hey are we still meeting later?"
```

## Reproducibility
Set seeds at top of `spam_classifier.py` (added during publication) for deterministic runs.

## TFLite Notes
The Bidirectional LSTM introduces `TensorList*` ops requiring `SELECT_TF_OPS` (Flex delegate). A pure builtin TFLite model would require replacing BiLSTM with simpler layers (e.g. `GlobalAveragePooling1D` or Conv + pooling). Current int-input conversion attempt (`convert_to_tflite_int.py`) still surfaces TensorList ops.

## Environment Variables
- `SPAM_MODEL_PATH`: Override default path to the Keras model for `inference.py`.

## Dataset Attribution
This project uses the **SMS Spam Collection Dataset** (SMSSpamCollection) from the UCI Machine Learning Repository.
- Original Source: http://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
- Cite: Almeida, T.A., Hidalgo, J.M.G., Yamakami, A. Contributions to the study of SMS Spam Filtering: New Collection and Results. Proceedings of the 11th ACM Symposium on Document Engineering (DocEng'11), Mountain View, CA, USA, 2011.

## Licensing
Code is released under the MIT License (see `LICENSE`). Dataset terms are governed by their original source; do not redistribute proprietary data.

## Quick Test
```bash
python - <<'PY'
from inference import predict_spam
print(predict_spam("Congratulations! You have won a prize."))
PY
```

## Future Improvements
- Replace BiLSTM with pooling architecture for pure builtin TFLite
- Add quantization (dynamic / int8) after simplifying model
- Add ROC-AUC metric & confusion matrix reporting
- Add automated CI workflow (lint + test + training smoke check)

## Disclaimer
Model trained on sample dataset; not production-grade. Evaluate fairness & performance before commercial use.
