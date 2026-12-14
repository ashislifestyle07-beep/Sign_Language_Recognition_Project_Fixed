# SignAI — Sign Language Word Recognition

A four-page Flask web application with a webcam-based sign/gesture recognition workflow.

## Pages
- `/` — Home
- `/about` — About the project and technology stack
- `/recognition` — Webcam gesture recognition
- `/history` — Saved predictions

## Requirements
- Windows 10/11
- Python 3.10–3.12 (Python 3.12 is recommended)
- A webcam
- Internet connection for Google Fonts (optional; the site has system-font fallbacks)

## Install and run (Windows)
Open this folder in VS Code. In the terminal:

```bash
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

If `py -3.12` is not available, use `python -m venv venv` instead.

## Important: train the model before recognition
The website design and pages work immediately, but AI predictions require your own collected samples and a trained model. This is a limited-vocabulary learning prototype, not a complete sign-language translator.

### 1. Collect gesture sequences
Stop the Flask server with Ctrl+C. Run:

```bash
python collect_data.py
```

Enter a label such as `Hello`, `Thank_You`, `Yes`, or `No`. Follow the terminal prompts. Press **S** to record a 30-frame sequence. Collect at least 30–50 sequences per label, with varied lighting, distance and hand position. Press **Q** to quit the webcam for the current label and enter another label.

The collector stores 30 frames × 63 MediaPipe hand-landmark values in `dataset/<label>/`.

### 2. Train the LSTM model
After collecting samples for at least two labels, run:

```bash
python train_model.py
```

The trained model and class labels are saved in `models/`.

### 3. Start the website again
```bash
python app.py
```
Open Recognition and allow webcam permission. The live hand skeleton/landmark dots should appear as soon as MediaPipe detects your hand, even before the LSTM model is trained. Word predictions require a trained model. Show one of the gestures included in your dataset.

## Notes
- Recognition uses one hand and 30 consecutive landmark frames.
- The confidence threshold is configurable in `app.py` (`CONFIDENCE_THRESHOLD`).
- Webcam access generally requires localhost or HTTPS.
- For best results, collect balanced samples for every label and keep the hand visible.
- The history is stored locally in `history.json`.
