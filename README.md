# Voice-Based Eldercare Assistant
### MSc Major Project — University of Hertfordshire (2025/26)

## Overview
A voice assistant designed to support older adults. It listens to the user, turns speech into text, works out what the user wants, notices the emotion in their voice, and replies in a suitable tone. It can also set and manage medication reminders.

## What it does
- **Speech recognition:** converts speech to text with faster-Whisper (tiny and small models compared), measuring accuracy with word error rate (WER) and latency
- **Speech emotion recognition:** a Wav2Vec2 model fine-tuned on the CREMA-D and RAVDESS emotional speech datasets and grouped into three classes (concerned, neutral, positive), compared against a simple baseline classifier and evaluated with accuracy and macro-F1
- **Intent detection:** six intents (set, show and cancel medication reminders, wellbeing check, summarise note, general question). A fine-tuned DistilBERT classifier is compared with a TF-IDF + logistic regression baseline, with rule-based matching as a fallback
- **Dialogue policy:** a tone-aware policy that adjusts the reply to the detected emotion and confidence
- **Medication reminders:** create, list and cancel reminders, with a background scheduler and an SQLite database
- **Web interface:** a Flask app with a simple browser page and a mobile page

## Evaluation (small-scale)
Emotion model (Wav2Vec2, 3 classes, balanced test set of 240 clips): accuracy 0.60, macro-F1 0.56. It is weaker at detecting the "concerned" class, which is the next thing I would improve.

The intent and speech-recognition evaluations use very small test sets (a few utterances and five short clips), so they show the pipeline works rather than giving reliable benchmark figures. The results files are in `eval/`.

## Repository contents
- `app.py` — Flask app and voice endpoint
- `asr/` — faster-Whisper wrapper
- `emotion/` — data preparation, training and inference for speech emotion
- `nlu/` — intent classifier training, calibration and inference
- `dialogue/` — tone-aware dialogue policy
- `reminders/`, `actions/` — reminder storage, scheduler and actions
- `eval/` — evaluation scripts and result files
- `templates/`, `static/` — web and mobile pages

Datasets, audio recordings and trained model weights are not included in this repository.

## Technologies Used
`Python` `Flask` `faster-Whisper` `Wav2Vec2` `DistilBERT` `HuggingFace Transformers` `PyTorch` `scikit-learn` `SQLite`

## Academic Context
Completed as the major project of the MSc in Artificial Intelligence and Robotics (with Advanced Research) at the University of Hertfordshire.

## Author
Dhanyashree Madappa Nethravathi — [LinkedIn](https://linkedin.com/in/dhanyashree-mn-4aba94340)
