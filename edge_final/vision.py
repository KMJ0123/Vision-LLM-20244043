import cv2
import json
import os
import time
import wave
import subprocess
import numpy as np
import mediapipe as mp
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO


YOLO_MODEL_PATH = "src/models/YOLO/yolo11n_int8.engine"
HAND_MODEL_PATH = "src/models/MediaPipe/hand_landmarker.task"

SCENE_PATH = "src/output/scene.json"    
TARGET_PATH = "src/output/target.json" 
GUIDE_PATH = "src/output/guide.json" 

BEEP_PATH = "src/audio/beep.wav"
BEEP_LONG_PATH = "src/audio/beep_long.wav"

# 시연에 쓰는 물건 (COCO 클래스 : 한국어 이름)
OBJECT_NAMES = {
    "mouse": "마우스",
    "remote": "리모컨",
    "cell phone": "휴대폰",
}

TOLERANCE = 40     # 손가락과 물건 중심 차이
MAX_DIST = 600     # 삐 간격 계산할 때 쓰는 최대 거리
SPEAK_TIME = 4     # 안내 멘트가 나오는 동안 삐 소리를 쉬는 시간

def save_json(path, data):
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    os.replace(temp_path, path)

def make_beep(path, seconds):
    rate = 16000
    t = np.arange(int(rate * seconds)) / rate
    sound = (np.sin(2 * np.pi * 880 * t) * 10000).astype(np.int16)
    with wave.open(path, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(sound.tobytes())

def play(path):
    subprocess.Popen(["aplay", "-q", path])


guide_id = 0
last_guide = None
speak_until = 0


def send_guide(status, direction=None):
    global guide_id, last_guide, speak_until
    if (status, direction) == last_guide:
        return
    last_guide = (status, direction)
    guide_id += 1
    speak_until = time.time() + SPEAK_TIME
    save_json(GUIDE_PATH, {"id": guide_id, "status": status, "direction": direction})
    print("[guide]", status, direction)

os.makedirs("src/output", exist_ok=True)
os.makedirs("src/audio", exist_ok=True)
make_beep(BEEP_PATH, 0.05)
make_beep(BEEP_LONG_PATH, 0.6)


yolo = YOLO(YOLO_MODEL_PATH)

base_option = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=1)
hand_detector = vision.HandLandmarker.create_from_options(options)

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

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
    exit()

# 최근 15프레임 동안 잡힌 물건
recent_classes = deque(maxlen=15)
last_scene_time = 0

# 찾을 물건 관련 변수
target = None
target_pos = None
last_seen_time = 0
phase = "x"

# 프로그램 시작 전에 남아있던 target.json은 무시
if os.path.exists(TARGET_PATH):
    target_modified = os.path.getmtime(TARGET_PATH)
else:
    target_modified = 0

# 잘못 움직이는지 확인용
check_time = 0
check_distance = 0
status = "move"

last_beep_time = 0


print("q : 종료")


while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, 0)
    h, w = frame.shape[:2]


    # 객체 탐지
    results = yolo.predict(
        source=frame,
        conf=0.4,
        iou=0.5,
        verbose=False,
    )

    result = results[0]
    output_frame = result.plot()


    # 책상 위 물건 목록 저장
    found_classes = set()

    for box in result.boxes:
        name = result.names[int(box.cls[0].item())]
        if name in OBJECT_NAMES:
            found_classes.add(name)

    recent_classes.append(found_classes)

    if time.time() - last_scene_time > 0.5:
        objects = []
        for name in OBJECT_NAMES:
            count = 0
            for classes in recent_classes:
                if name in classes:
                    count += 1
            if count >= 8:
                objects.append({"class": name, "name": OBJECT_NAMES[name]})

        save_json(SCENE_PATH, {"objects": objects})
        last_scene_time = time.time()


    # 찾을 물건이 새로 들어왔는지 확인 
    if os.path.exists(TARGET_PATH):
        modified = os.path.getmtime(TARGET_PATH)
        if modified != target_modified:
            target_modified = modified
            with open(TARGET_PATH, "r", encoding="utf-8") as file:
                target = json.load(file)["target"]  

            target_pos = None
            last_seen_time = 0
            phase = "x"
            last_guide = None
            print("[target]", target)

    if target is None:
        cv2.imshow("Edge Vision", output_frame)
        continue


    # 찾을 물건 위치
    target_boxes = []

    for box in result.boxes:
        if result.names[int(box.cls[0].item())] == target:
            target_boxes.append(box)

    if len(target_boxes) > 0:
        best_box = max(target_boxes, key=lambda box: float(box.conf[0].item()))
        x1, y1, x2, y2 = best_box.xyxy[0].cpu().tolist()
        target_pos = ((x1 + x2) / 2, (y1 + y2) / 2)
        last_seen_time = time.time()

    # 손에 가려서 안 보일 수 있으니 3초 동안은 마지막으로 본 위치 사용
    if target_pos is None or time.time() - last_seen_time > 3:
        send_guide("lost")
        cv2.imshow("Edge Vision", output_frame)
        continue


    # 손 탐지 
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if len(hand_result.hand_landmarks) == 0:
        send_guide("no_hand")
        cv2.imshow("Edge Vision", output_frame)
        continue

    hand = hand_result.hand_landmarks[0]

    palm_x = (hand[0].x + hand[5].x + hand[17].x) / 3
    palm_y = (hand[0].y + hand[5].y + hand[17].y) / 3
    palm = (palm_x * w, palm_y * h)


    # 방향 계산
    dx = target_pos[0] - palm[0]
    dy = target_pos[1] - palm[1]

    if phase == "x":
        distance = abs(dx)

        if distance <= TOLERANCE:
            send_guide("stop")
            play(BEEP_LONG_PATH)
            phase = "y"
            check_time = 0
            continue

        direction = "right" if dx > 0 else "left"

    else:
        if abs(dx) > TOLERANCE * 2:
            phase = "x"
            check_time = 0
            continue

        distance = abs(dy)

        if distance <= TOLERANCE:
            send_guide("arrived")
            play(BEEP_LONG_PATH)
            target = None
            continue

        # 화면 위쪽이 몸에서 먼 쪽
        direction = "forward" if dy < 0 else "back"


    # 잘못 움직이는지 확인
    if time.time() - check_time > 1:
        if check_time != 0 and distance > check_distance + 30:
            status = "wrong"
        else:
            status = "move"

        check_time = time.time()
        check_distance = distance

    send_guide(status, direction)


    # 삐 소리
    interval = distance / MAX_DIST * 0.8
    interval = min(0.8, max(0.08, interval))

    if time.time() > speak_until and time.time() - last_beep_time > interval:
        play(BEEP_PATH)
        last_beep_time = time.time()


    # 화면 출력
    cv2.circle(output_frame, (int(palm[0]), int(palm[1])), 10, (0, 0, 255), -1)
    cv2.circle(output_frame, (int(target_pos[0]), int(target_pos[1])), 10, (0, 255, 0), -1)
    cv2.line(output_frame, (int(palm[0]), int(palm[1])), (int(target_pos[0]), int(target_pos[1])), (255, 255, 0), 2)
    cv2.putText(output_frame, f"{phase} {status} {direction} {distance:.0f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Edge Vision", output_frame)


hand_detector.close()
cap.release()
cv2.destroyAllWindows()
