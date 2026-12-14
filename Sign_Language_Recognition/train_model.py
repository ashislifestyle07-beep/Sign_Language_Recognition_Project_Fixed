"""Train an LSTM classifier from the sequences saved by collect_data.py."""
import os
import json
import numpy as np
import tensorflow as tf

DATASET_DIR = "dataset"
MODEL_DIR = "models"
SEQUENCE_LENGTH = 30
FEATURE_COUNT = 63

def load_dataset():
    sequences, targets, labels = [], [], []
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError("dataset folder is missing. Run collect_data.py first.")

    for label in sorted(os.listdir(DATASET_DIR)):
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(folder):
            continue
        samples = []
        for filename in sorted(os.listdir(folder)):
            if filename.endswith(".npy"):
                sample = np.load(os.path.join(folder, filename))
                if sample.shape == (SEQUENCE_LENGTH, FEATURE_COUNT):
                    samples.append(sample.astype(np.float32))
        if samples:
            labels.append(label)
            sequences.extend(samples)
            targets.extend([label] * len(samples))

    if len(labels) < 2:
        raise ValueError("Collect samples for at least TWO different gesture labels.")
    if min(sum(1 for target in targets if target == label) for label in labels) < 10:
        raise ValueError("Collect at least 10 valid sequences for every label; 30–50 is recommended.")

    label_to_id = {label: index for index, label in enumerate(labels)}
    x = np.asarray(sequences, dtype=np.float32)
    y = np.asarray([label_to_id[target] for target in targets], dtype=np.int32)
    return x, y, labels

def main():
    tf.keras.utils.set_random_seed(42)
    x, y, labels = load_dataset()
    print(f"Loaded {len(x)} samples across {len(labels)} labels: {labels}")

    # Shuffle before splitting while keeping X and y aligned.
    indices = np.random.permutation(len(x))
    x, y = x[indices], y[indices]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQUENCE_LENGTH, FEATURE_COUNT)),
        tf.keras.layers.Masking(mask_value=0.0),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(labels), activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        )
    ]

    model.fit(
        x, y,
        epochs=60,
        batch_size=16,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, "sign_language_model.keras"))
    with open(os.path.join(MODEL_DIR, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    print("\nTraining complete!")
    print("Saved model to models/sign_language_model.keras")
    print("Saved labels to models/labels.json")
    print("Now run: python app.py")

if __name__ == "__main__":
    main()
