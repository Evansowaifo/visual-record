import cv2
import numpy as np
import csv
import pandas as pd
import os
from datetime import datetime
from keras_facenet import FaceNet
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity

# --- Load Models Once ---
model = YOLO("best.pt")
embedder = FaceNet()
device = 0  # or 'cpu'

# --- Load Embeddings Once ---
known_labels = []
known_embeddings = []

with open('face_embeddings.csv', 'r', newline='') as f:
    reader = csv.reader(f)
    for row in reader:
        if row[0] == 'label' or not row:
            continue
        known_labels.append(row[0])
        known_embeddings.append(np.array(row[1:], dtype=np.float32))

known_embeddings = np.array(known_embeddings)

# --- Attendance Setup ---
attendance = []
csv_path = "attendance_log.csv"

if os.path.exists(csv_path):
    existing_df = pd.read_csv(csv_path)
else:
    existing_df = pd.DataFrame(columns=["Label", "Day", "Date", "Time"])

# --- Start Camera ---
cam = cv2.VideoCapture(0)

print("📷 Starting camera. Press ESC to stop...")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    results = model.predict(frame, device=device, conf=0.4)[0]

    for box in results.boxes.data.tolist():
        x1, y1, x2, y2, _, _ = box
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        face = frame[y1:y2, x1:x2]

        try:
            # Embed face
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_resized = cv2.resize(face_rgb, (160, 160))
            face_input = np.expand_dims(face_resized, axis=0)
            embedding = embedder.embeddings(face_input)[0].reshape(1, -1)

            # Compare to DB
            sims = cosine_similarity(embedding, known_embeddings)[0]
            best_idx = np.argmax(sims)
            best_score = sims[best_idx]
            label = known_labels[best_idx] if best_score > 0.8 else "Unknown"

            # Mark attendance
            if label != "Unknown" and not any(row['Label'] == label for row in attendance):
                now = datetime.now()
                attendance.append({
                    "Label": label,
                    "Day": now.strftime("%A"),
                    "Date": now.strftime("%Y-%m-%d"),
                    "Time": now.strftime("%H:%M:%S")
                })

            # Draw label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({best_score:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        except Exception as e:
            print("⚠️ Face error:", e)
            continue

    # Show window
    cv2.imshow("🎥 Real-Time Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cam.release()
cv2.destroyAllWindows()

# --- Save Attendance ---
new_attendance = [
    row for row in attendance
    if row["Label"] not in existing_df["Label"].values
]

if new_attendance:
    new_df = pd.DataFrame(new_attendance)
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    combined_df.to_csv(csv_path, index=False)
    print("✅ Attendance updated.")
else:
    print("ℹ️ No new unique faces to log.")
