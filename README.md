# BUHOOR — Arabic Poetry Meter Classification

BUHOOR is an educational Arabic NLP project that classifies a written Arabic poetry verse into one of the meter labels stored in a character-level bidirectional LSTM (BiLSTM) checkpoint. A small Flask application serves an Arabic right-to-left web interface and a JSON prediction endpoint.

> **Evidence note:** The included checkpoint loads successfully with the `CharBiLSTM` architecture in `app.py`. This confirms compatibility of the saved state with the inference implementation; it does not verify the model's predictive accuracy. No training dataset, training notebook, evaluation report, or documented benchmark metrics were supplied with this project.

## Project Overview

The application accepts one verse, normalizes and encodes its characters, runs the BiLSTM, and returns the highest-scoring meter label together with up to five Softmax scores. The checkpoint contains 14 labels and the character vocabulary used by the application.

## Problem Statement

Arabic poetic meter classification depends on the written form of a verse and can be affected by spelling, diacritics, and prosodic variation. BUHOOR demonstrates an automated character-level classification workflow; it is not an authoritative substitute for expert prosodic analysis.

## Objectives

- Provide an interactive Arabic RTL interface for entering a verse.
- Demonstrate character-level neural text classification with a BiLSTM.
- Return a predicted meter label and a ranked list of model scores.
- Keep the model output's uncertainty and the lack of verified evaluation clear.

## Model Architecture

The inference model defined in `app.py` is `CharBiLSTM`:

- Character embedding dimension: 64.
- Two-layer, bidirectional LSTM with hidden size 192 per direction and dropout 0.3 between recurrent layers.
- Masked mean and max pooling over the sequence representations.
- Dropout followed by a linear layer producing 14 class logits.

The checkpoint contains `model_state`, `char2id`, `AR`, `CHAR_MAX`, and `NUM_LABELS`. The model is instantiated from these metadata and loaded with strict state-dictionary matching. Its stored maximum sequence length is 110 characters. No training code or training configuration was supplied, so the training procedure and checkpoint provenance cannot be independently verified.

## Arabic Text Preprocessing

`clean_verse` in `app.py` applies the following operations:

1. Normalize selected Arabic/Persian letter forms to Arabic letters.
2. Remove Arabic diacritics and tatweel.
3. Replace characters outside the Arabic letter range and whitespace with spaces.
4. Collapse repeated whitespace and trim the result.

The API rejects input that is empty after cleaning. The inference sequence is truncated to the checkpoint's maximum length; characters absent from the vocabulary use the unknown-character index. The application code comments that this cleaner matches the training cleaner, but the training source was not supplied for independent comparison.

## Prediction Workflow

1. The browser sends the verse as JSON to `POST /api/predict`.
2. Flask accepts a JSON object, then checks that `verse` is a non-empty string and is no longer than 300 characters; malformed or non-object JSON receives HTTP 400.
3. The application cleans and encodes the verse, then runs inference with the saved checkpoint.
4. Softmax ranks the 14 model outputs; the API returns the top five labels and scores.
5. The page displays the leading label and score bars.

The displayed percentages are **Softmax model scores**, not calibrated probabilities and not guarantees that a meter label is correct.

## Application Features

- Arabic RTL single-page interface served at `/`.
- Example-verse and clear-text controls.
- Flask JSON endpoint at `/api/predict`.
- Top-five score display and input validation.
- Model loading from `buhoor_bilstm.pt` beside `app.py`.
- CPU inference by default when CUDA is unavailable; the runtime selects CUDA when available.

## Installation

Use Python 3.10 or later and create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file lists Flask and PyTorch without exact version pins. PyTorch installation can vary by operating system and hardware; choose a compatible build if the default package installation is unsuitable for your machine.

## How to Run

From the project directory, start the local Flask server:

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in a browser. Keep `buhoor_bilstm.pt` in the same directory as `app.py`. The root route serves `index.html`; opening that file directly will not connect it to the Flask prediction endpoint.

## Example Usage

Send a verse to the API while the server is running:

```powershell
$body = @{ verse = 'قفا نبك من ذكرى حبيب ومنزل' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/predict -ContentType 'application/json; charset=utf-8' -Body $body
```

The response includes `cleaned_text`, `winner`, and `top5`, where each top-five entry has a meter `name` and a `probability` field containing a percentage-form Softmax score.

## Limitations

- No training corpus or dataset source accompanies the application and checkpoint.
- No documented train/validation/test split, accuracy, or evaluation results were supplied. Predictive performance has not been independently verified; this project makes no accuracy claim.
- The checkpoint's training history, provenance, and redistribution terms are not documented.
- Softmax scores may be poorly calibrated and do not guarantee correct meter identification.
- The cleaner removes diacritics and punctuation and normalizes selected letters; poetic spelling, prosodic variants, and meter-specific conventions may affect predictions.
- Inputs are limited to 300 characters by the API and truncated to 110 characters for model inference.
- The included environment was able to load the checkpoint and serve smoke-test predictions, but emitted a warning that NumPy is absent. NumPy is not listed in `requirements.txt`; no dependency was installed during review.
- The application is intended for local educational demonstration, not scholarly adjudication or operational decisions.

## Future Improvements

- Document the training corpus, its source and license, preprocessing used during training, and checkpoint provenance.
- Add a reproducible training/evaluation pipeline with fixed data splits and per-class metrics.
- Evaluate on held-out verses and review errors with Arabic prosody specialists.
- Assess score calibration and document appropriate interpretation of model outputs.
- Add automated tests for text normalization, checkpoint compatibility, API validation, and model responses.
- Define and document licensing for the application code and model weights before redistribution.

## Acknowledgment

The supplied files do not identify project contributors or establish whether this was an individual or group project. Add contributor acknowledgments only after confirming the appropriate attribution.
