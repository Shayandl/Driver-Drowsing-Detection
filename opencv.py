import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import math

EAR_THRESHOLD = 0.21
CLOSED_FRAMES = 20

mp_face_mesh = mp.solutions.face_mesh

pygame.mixer.init(frequency=44100)

sample_rate = 44100
duration = 0.4
frequency = 850

t = np.linspace(
    0, duration,
    int(sample_rate * duration),
    endpoint=False
)

wave = 0.35 * np.sin(2 * np.pi * frequency * t)

audio = np.int16(wave * 32767)
stereo_audio = np.column_stack((audio, audio))

alarm_sound = pygame.sndarray.make_sound(stereo_audio)


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def distance(p1, p2):
    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


def calculate_ear(landmarks, eye_points, width, height):

    points = []

    for index in eye_points:
        x = int(landmarks[index].x * width)
        y = int(landmarks[index].y * height)

        points.append((x, y))

    vertical_1 = distance(points[1], points[5])
    vertical_2 = distance(points[2], points[4])

    horizontal = distance(points[0], points[3])

    if horizontal == 0:
        return 0

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found!")
    raise SystemExit

closed_counter = 0
alarm_playing = False

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame error")
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:

            face = results.multi_face_landmarks[0]

            landmarks = face.landmark

            # محاسبه EAR هر چشم
            left_ear = calculate_ear(
                landmarks,
                LEFT_EYE,
                width,
                height
            )

            right_ear = calculate_ear(
                landmarks,
                RIGHT_EYE,
                width,
                height
            )

            ear = (left_ear + right_ear) / 2

            cv2.putText(
                frame,
                f"EAR: {ear:.2f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )
            
            if ear < EAR_THRESHOLD:

                closed_counter += 1

            else:

                closed_counter = 0

                if alarm_playing:
                    alarm_sound.stop()
                    alarm_playing = False

            
            if closed_counter >= CLOSED_FRAMES:

                cv2.putText(
                    frame,
                    "WARNING: EYES CLOSED!",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    3
                )

                if not alarm_playing:
                    alarm_sound.play(-1)
                    alarm_playing = True

            else:

                cv2.putText(
                    frame,
                    "Driver Monitoring Active",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        else:

            cv2.putText(
                frame,
                "Face Not Detected",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            closed_counter = 0

            if alarm_playing:
                alarm_sound.stop()
                alarm_playing = False

        
        cv2.imshow(
            "Driver Safety Assistant",
            frame
        )

        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


if alarm_playing:
    alarm_sound.stop()

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

print("Program closed.")