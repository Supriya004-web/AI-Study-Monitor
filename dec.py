import cv2
import mediapipe as mp
import numpy as np
import time
from ultralytics import YOLO

# -------------------- INITIAL SETUP --------------------

# Load YOLO model
yolo_model = YOLO("yolov8n.pt")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# -------------------- FUNCTIONS --------------------

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def detect_phone(frame):
    results = yolo_model(frame, verbose=False)
    phone_detected = False

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]

            if label == "cell phone":
                phone_detected = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "Phone", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return phone_detected

# -------------------- MAIN --------------------

cap = cv2.VideoCapture(0)

sleep_counter = 0
distracted_time = 0
start_time = time.time()

EAR_THRESHOLD = 0.20
SLEEP_FRAMES = 10

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    state = "Focused"

    # -------------------- PHONE DETECTION --------------------
    phone_detected = detect_phone(frame)

    # -------------------- FACE & EYE DETECTION --------------------
    if phone_detected:
        state = "Using Phone"

    elif results.multi_face_landmarks is None:
        state = "Distracted (No Face)"

    else:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            landmarks = [(int(lm.x*w), int(lm.y*h)) for lm in face_landmarks.landmark]

            left_eye = np.array([landmarks[i] for i in LEFT_EYE])
            right_eye = np.array([landmarks[i] for i in RIGHT_EYE])

            left_EAR = eye_aspect_ratio(left_eye)
            right_EAR = eye_aspect_ratio(right_eye)
            EAR = (left_EAR + right_EAR) / 2

            # DEBUG (optional)
            # print(EAR)

            cv2.putText(frame, f"EAR: {round(EAR,2)}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # Draw eyes
            for (x, y) in left_eye:
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
            for (x, y) in right_eye:
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Drowsiness detection
            if EAR < EAR_THRESHOLD:
                sleep_counter += 1
                if sleep_counter > SLEEP_FRAMES:
                    state = "Drowsy"
            else:
                sleep_counter = 0
                state = "Focused"

    # -------------------- DISTRACTION LOGIC --------------------
    if state in ["Using Phone", "Drowsy", "Distracted (No Face)"]:
        distracted_time += 1
    else:
        distracted_time = 0

    # -------------------- ALERT SYSTEM --------------------
    if state == "Using Phone":
        alert = "📱 Put your phone away!"
    elif distracted_time > 60:
        alert = "⛔ Take a Break!"
    elif distracted_time > 30:
        alert = "🚨 Strong Warning!"
    elif distracted_time > 10:
        alert = "⚠️ Stay Focused!"
    else:
        alert = "✅ Good Focus"

    # -------------------- FOCUS SCORE --------------------
    focus_score = max(0, 100 - distracted_time)

    # -------------------- DISPLAY --------------------
    cv2.putText(frame, f"State: {state}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f"Alert: {alert}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.putText(frame, f"Focus Score: {focus_score}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("AI Study Monitor", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()