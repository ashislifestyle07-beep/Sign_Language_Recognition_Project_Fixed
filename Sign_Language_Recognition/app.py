from flask import Flask, render_template, request, jsonify
import base64
import json
import os
import time
import uuid
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "signai-local-development-key")

MODEL_PATH = os.path.join("models", "sign_language_model.keras")
LABEL_PATH = os.path.join("models", "labels.json")
HISTORY_PATH = "history.json"
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.65
PREDICTION_COOLDOWN = 2.0

mp_hands = mp.solutions.hands
hand_tracker = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
)

model = None
labels = []
sequences = {}
last_saved_at = {}

def load_model_if_available():
    global model, labels
    if os.path.exists(MODEL_PATH) and os.path.exists(LABEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            with open(LABEL_PATH, "r", encoding="utf-8") as f:
                labels = json.load(f)
        except Exception as exc:
            print(f"[SignAI] Model could not be loaded: {exc}")
            model, labels = None, []
    else:
        model, labels = None, []

def read_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []

def save_prediction(word, confidence):
    records = read_history()
    records.insert(0, {
        "word": str(word),
        "confidence": round(float(confidence) * 100, 1),
        "time": datetime.now().strftime("%d %b %Y, %I:%M:%S %p")
    })
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(records[:200], f, indent=2)

@app.route("/")
def home():
    return render_template("index.html", page="home")

@app.route("/about")
def about():
    return render_template("about.html", page="about")

@app.route("/recognition")
def recognition():
    return render_template("recognition.html", page="recognition")

@app.route("/history")
def history():
    return render_template("history.html", page="history")

@app.route("/api/status")
def status():
    return jsonify({
        "model_ready": model is not None,
        "labels": labels,
        "sequence_length": SEQUENCE_LENGTH
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image", "")
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        if not image_data:
            return jsonify({"success": False, "message": "No camera frame received."}), 400

        raw = base64.b64decode(image_data)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"success": False, "message": "Could not read camera frame."}), 400

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hand_tracker.process(rgb)

        client_id = payload.get("client_id") or "browser"
        if not result.multi_hand_landmarks:
            sequences[client_id] = []
            return jsonify({
                "success": False,
                "model_ready": model is not None,
                "hand_detected": False,
                "progress": 0,
                "landmarks": [],
                "message": "No hand detected — place one hand inside the frame."
            })

        hand_points = result.multi_hand_landmarks[0].landmark
        visible_landmarks = [[float(point.x), float(point.y)] for point in hand_points]
        landmarks = []
        for point in hand_points:
            landmarks.extend([point.x, point.y, point.z])

        sequence = sequences.setdefault(client_id, [])
        sequence.append(landmarks)
        if len(sequence) > SEQUENCE_LENGTH:
            del sequence[:-SEQUENCE_LENGTH]

        progress = len(sequence)
        if model is None:
            return jsonify({
                "success": True,
                "model_ready": False,
                "hand_detected": True,
                "progress": progress,
                "landmarks": visible_landmarks,
                "message": "Hand detected! Landmark tracking is working. Train the model to recognize words."
            })

        if progress < SEQUENCE_LENGTH:
            return jsonify({
                "success": True,
                "model_ready": True,
                "hand_detected": True,
                "progress": progress,
                "landmarks": visible_landmarks,
                "message": "Hand detected — collecting movement sequence."
            })

        model_input = np.asarray(sequence, dtype=np.float32).reshape(1, SEQUENCE_LENGTH, 63)
        probabilities = model.predict(model_input, verbose=0)[0]
        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        predicted_word = labels[class_index] if class_index < len(labels) else "Unknown"

        now = time.time()
        saved = False
        if confidence >= CONFIDENCE_THRESHOLD:
            previous = last_saved_at.get(client_id, 0)
            if now - previous >= PREDICTION_COOLDOWN:
                save_prediction(predicted_word, confidence)
                last_saved_at[client_id] = now
                saved = True

        if confidence < CONFIDENCE_THRESHOLD:
            return jsonify({
                "success": False,
                "model_ready": True,
                "hand_detected": True,
                "progress": progress,
                "landmarks": visible_landmarks,
                "confidence": round(confidence * 100, 1),
                "message": "Gesture is not clear enough. Try holding the sign steadily."
            })

        return jsonify({
            "success": True,
            "model_ready": True,
            "hand_detected": True,
            "progress": progress,
            "landmarks": visible_landmarks,
            "word": predicted_word,
            "confidence": round(confidence * 100, 1),
            "saved": saved,
            "message": "Gesture recognized"
        })

    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"success": False, "message": f"Prediction error: {exc}"}), 500

@app.route("/api/history")
def api_history():
    return jsonify(read_history())

@app.route("/api/clear-history", methods=["POST"])
def clear_history():
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump([], f)
    return jsonify({"success": True})

if __name__ == "__main__":
    os.makedirs("dataset", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    load_model_if_available()
    print("[SignAI] Model ready." if model is not None else "[SignAI] No trained model yet. Website will run; train before recognition.")
    app.run(host="127.0.0.1", port=5000, debug=True)
