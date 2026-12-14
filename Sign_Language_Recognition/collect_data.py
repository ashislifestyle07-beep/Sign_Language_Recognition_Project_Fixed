"""Collect 30-frame MediaPipe hand landmark sequences for each gesture label."""
import os
import cv2
import numpy as np
import mediapipe as mp

SEQUENCE_LENGTH = 30
SAMPLES_PER_LABEL = 40
DATASET_DIR = "dataset"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    print("\nSIGN AI — DATA COLLECTION")
    print("Enter a gesture label (example: Hello, Thank_You, Yes, No).")
    print("Press S to record a sample, Q to finish this label and enter another.")
    print("Aim for 40 or more samples per label.\n")

    while True:
        label = input("Gesture label (or type EXIT to finish): ").strip().replace(" ", "_")
        if label.upper() == "EXIT":
            break
        if not label:
            print("Please enter a label.")
            continue

        folder = os.path.join(DATASET_DIR, label)
        os.makedirs(folder, exist_ok=True)
        existing = len([name for name in os.listdir(folder) if name.endswith(".npy")])
        print(f"\nCollecting '{label}'. Existing samples: {existing}. Target: {SAMPLES_PER_LABEL}.")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open webcam. Check camera permission and close other camera apps.")
            return

        frames = []
        recording = False
        sample_count = existing

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    landmarks = []
                    for point in hand.landmark:
                        landmarks.extend([point.x, point.y, point.z])
                    if recording:
                        frames.append(landmarks)
                        if len(frames) >= SEQUENCE_LENGTH:
                            sample_count += 1
                            path = os.path.join(folder, f"sample_{sample_count:04d}.npy")
                            np.save(path, np.asarray(frames[:SEQUENCE_LENGTH], dtype=np.float32))
                            frames = []
                            recording = False
                            print(f"Saved sample {sample_count}: {path}")
                else:
                    if recording:
                        frames = []

                instruction = "Recording... keep moving" if recording else "Press S to capture 30 frames | Q to change label"
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 76), (12, 18, 35), -1)
                cv2.putText(frame, f"Label: {label} | Samples: {sample_count}", (16, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(frame, instruction, (16, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 190, 255), 1)
                cv2.imshow("SignAI Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("s") and not recording:
                    frames = []
                    recording = True
                    print("Recording sample — keep your hand visible.")
                elif key == ord("q"):
                    break

        cap.release()
        cv2.destroyAllWindows()
        print(f"Finished '{label}'. Total samples: {sample_count}\n")

    print("Data collection finished. Next run: python train_model.py")

if __name__ == "__main__":
    main()
