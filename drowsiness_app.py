import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
import time

# 🎤 Soft voice alert
def play_peaceful_voice():
    engine = pyttsx3.init()
    engine.setProperty('rate', 130)
    engine.setProperty('volume', 0.9)
    engine.say("Please stay alert. You seem to be feeling sleepy.")
    engine.runAndWait()

# 🧠 Mediapipe Setup
mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def euclidean_dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(eye_points):
    A = euclidean_dist(eye_points[1], eye_points[5])
    B = euclidean_dist(eye_points[2], eye_points[4])
    C = euclidean_dist(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)

# 🖥️ Streamlit UI
st.set_page_config(page_title="Drowsiness Detection", layout="wide")
st.title("🛑 Driver Drowsiness Detection System")

run = st.checkbox("🎥 Start Camera")
frame_window = st.image([])

EAR_THRESHOLD = 0.25
CLOSED_FRAMES_THRESHOLD = 30
closed_frames = 0
alerted = False

if run:
    cap = cv2.VideoCapture(0)
    prev_time = 0

    with mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1) as face_mesh:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape
                    landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

                    left_eye = [landmarks[i] for i in LEFT_EYE]
                    right_eye = [landmarks[i] for i in RIGHT_EYE]

                    left_ear = eye_aspect_ratio(left_eye)
                    right_ear = eye_aspect_ratio(right_eye)
                    avg_ear = (left_ear + right_ear) / 2.0

                    if avg_ear < EAR_THRESHOLD:
                        closed_frames += 1
                    else:
                        closed_frames = 0
                        alerted = False

                    if closed_frames > CLOSED_FRAMES_THRESHOLD and not alerted:
                        st.warning("😴 You seem to be drowsy...")
                        play_peaceful_voice()
                        alerted = True

                    for x, y in left_eye + right_eye:
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # FPS Display
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
            prev_time = curr_time

            cv2.putText(frame, f'FPS: {int(fps)}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
