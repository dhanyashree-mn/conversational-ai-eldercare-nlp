# Voice-Based Eldercare Assistant
### MSc Major Project — University of Hertfordshire (2025/26)

## Overview
A voice assistant designed to support older adults. It listens to the user, turns speech into text, works out what the user wants, notices the emotion in their voice, and replies in a suitable tone. It can also set and manage medication reminders.

## What it does
- **Speech recognition:** converts speech to text with faster-Whisper, and measures accuracy with word error rate (WER) on noisy test audio
- **Speech emotion recognition:** a Wav2Vec2 model fine-tuned on the CREMA-D and RAVDESS emotional speech datasets, evaluated with accuracy and macro-F1
- **Intent detection:** rule-based matching plus a scikit-learn classifier with calibrated confidence, evaluated on speech-recognised text
- **Dialogue policy:** a tone-aware policy that adjusts the reply to the detected emotion and confidence
- **Medication reminders:** create, list and cancel reminders, with a background scheduler and an SQLite database
- **Web interface:** a Flask app

## Technologies Used
`Python` `Flask` `faster-Whisper` `Wav2Vec2` `HuggingFace Transformers` `PyTorch` `scikit-learn` `SQLite`

## About this repository
This repository is a summary of my MSc major project. The full code and evaluation results are in my project report, which I am happy to share on request.

## Academic Context
Completed as the major project of the MSc in Artificial Intelligence and Robotics (with Advanced Research) at the University of Hertfordshire.

## Author
Dhanyashree Madappa Nethravathi — [LinkedIn](https://linkedin.com/in/dhanyashree-mn-4aba94340)
