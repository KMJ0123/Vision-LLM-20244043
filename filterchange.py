import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")  # 모델 경로 지정하는 옵션
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)                   # 모델 경로와 최대 손 개수 지정
hand_detector = vision.HandLandmarker.create_from_options(options)  

green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

kalman = cv2.KalmanFilter(4, 2)

# Transition Matrix (상태 전이 행렬)
kalman.transitionMatrix = np.array(
    [
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ],
    dtype=np.float32,
)

# Measurement Matrix (측정 행렬)
# 측정값으로부터 x, y만 관측
kalman.measurementMatrix = np.array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ],
    dtype=np.float32,
)

# Process Noise Covariance Matrix (프로세스 노이즈 공분산)
# 값이 클수록 모델 예측보다 측정값 변화에 더 유연하게 반응
kalman.processNoiseCov = np.array(
    [
        [1e-2, 0, 0, 0],
        [0, 1e-2, 0, 0],
        [0, 0, 5e-2, 0],
        [0, 0, 0, 5e-2],
    ],
    dtype=np.float32,
)

# Measurement Noise Covariance Matrix (측정 노이즈 공분산)
# 값이 클수록 측정값을 덜 신뢰하고 예측값을 더 신뢰
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0

# Posteriori Error Covariance Matrix (초기 추정 오차 공분산)
kalman.errorCovPost = np.eye(4, dtype=np.float32)

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

MODES = ["NONE", "Gray", "Blur", "Edge", "Color shift"]

def apply_filter(img, mode):
    if mode == 1:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mode == 2:
        return cv2.GaussianBlur(img, (31,31), 0)
    if mode == 3:
        edge = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(cv2.Canny(img, 50, 150), cv2.COLOR_GRAY2BGR)
    if mode == 4:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        h = ((h.astype(np.int32)+90 % 180).astype(np.uint8))

        return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
    return img

def count_finger(hand):
    wrist = np.array([hand[0].x, hand[0].y])
    count = 0
    for tip, pip in [(8,6), (12, 10), (16, 14), (20, 18)]:
        t = np.array([hand[tip].x, hand[tip].y])
        p = np.array([hand[pip].x, hand[pip].y])
        if np.linalg.norm(t - wrist) > np.linalg.norm(p - wrist):
            count += 1
    return count

found = False
radius = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    h, w = frame.shape[:2]

    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, green_lower, green_upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        mask,        
        cv2.RETR_EXTERNAL,       
        cv2.CHAIN_APPROX_SIMPLE 
    
    )
    contour = [c for c in contours if cv2.contourArea(c) > 500]

    if len(contours) > 0:
        contour = max(contours, key = cv2.contourArea)
        
        (x, y), radius = cv2.minEnclosingCircle(contour)
        M = cv2.moments(contour)

        if not found:
            init = np.array([[x], [y], [0], [0]], np.float32)
            kalman.statePre, kalman.statePost = init.copy(), init.copy()
            found = True

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        fingers = count_finger(result.hand_landmarks[0]) if result.hand_landmarks else 0
        mode = fingers

        if found:
            state = kalman.predict()

            if len(contours) > 0:
                state = kalman.correct(np.array([[x], [y]], np.float32))
            cx, cy = int(state[0,0]), int(state[1,0])
            lens_r = max(int(radius *2), 80)

            if mode > 0:
                filtered = apply_filter(frame, mode)
                lens = np.zeros((h, w), np.uint8)
                cv2.circle(lens, (cx, cy), lens_r, 255, -1)
                frame[lens == 255] = filtered[lens == 255]

            cv2.circle(frame, (cx, cy), lens_r, (0, 255), 3)
            cv2.putText(frame, MODES[mode], (cx - lens_r, cy - lens_r -10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255),2)
    cv2.imshow("Filter Change", frame)


hand_detector.close()
cap.release()
cv2.destroyAllWindows()