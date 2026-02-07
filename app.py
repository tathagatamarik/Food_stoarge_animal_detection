import streamlit as st
import cv2
import tempfile
import time
import numpy as np
from collections import deque
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
YOLO_CONFIDENCE = 0.25
FRAMES_TO_CONFIRM = 3

MIN_PEST_AREA = 40        # very small motion (cockroach, spider or anything else)
MAX_PEST_AREA = 300       # prevents noise
MIN_PERSISTENCE = 4       # frames to confirm micro tiny movements 

YOLO_ANIMAL_CLASSES = {
    "mouse",
    "cat",
    "dog"
}

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return YOLO("yolov8s.pt")

model = load_model()

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Food Storage Pest Detection", layout="wide")
st.title("Food Storage CCTV – Destructive Animal and Pest Detection")

uploaded_video = st.file_uploader(
    "Upload CCTV video",
    type=["mp4", "avi", "mov"]
)

frame_box = st.empty()
status_box = st.empty()

# =========================
# VIDEO PROCESSING
# =========================
if uploaded_video is not None:
    temp_video = tempfile.NamedTemporaryFile(delete=False)
    temp_video.write(uploaded_video.read())

    cap = cv2.VideoCapture(temp_video.name)

    animal_buffer = deque(maxlen=FRAMES_TO_CONFIRM)
    pest_buffer = deque(maxlen=MIN_PERSISTENCE)

    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=600,
        varThreshold=12,
        detectShadows=False
    )

    st.success("Processing started")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg_mask = back_sub.apply(gray)

        fg_mask = cv2.medianBlur(fg_mask, 5)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        destructive_animal = False
        pest_detected = False

        # =========================
        # YOLO big size creature detection
        # =========================
        yolo_results = model(frame, verbose=False)[0]

        for box in yolo_results.boxes:
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            conf = float(box.conf[0])

            if conf < YOLO_CONFIDENCE:
                continue

            if class_name in YOLO_ANIMAL_CLASSES:
                destructive_animal = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    frame,
                    "DESTRUCTIVE ANIMAL",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

        # =========================
        # Non humn but living object motion detection
        # =========================
        for cnt in contours:
            area = cv2.contourArea(cnt)

            if MIN_PEST_AREA <= area <= MAX_PEST_AREA:
                x, y, w, h = cv2.boundingRect(cnt)
                pest_detected = True

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (255, 0, 0),
                    1
                )

        animal_buffer.append(destructive_animal)
        pest_buffer.append(pest_detected)

        if animal_buffer.count(True) >= FRAMES_TO_CONFIRM:
            status_box.error("RED FLAG: Destructive animal detected")
        elif pest_buffer.count(True) >= MIN_PERSISTENCE:
            status_box.error("RED FLAG: suspicious activity detected")
        else:
            status_box.success("SAFE: No destructive activity detected")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_box.image(frame_rgb, channels="RGB")

        time.sleep(0.03)

    cap.release()
    st.info("Video processing completed")
