# TODO: 배운 기술(이미지 전처리, 특징 추출)을 활용하여 실시간으로 객체를 검출
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 초록 LAB lower/upper range
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# TODO: 각 프레임 이미지를 전처리
    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lab = cv2.merge((clahe.apply(l), a, b))

# TODO: Color Segmentation으로 Binary Mask 생성
    mask = cv2.inRange(lab, green_lower, green_upper)

# TODO: Morphological Operation을 적용하여 객체 영역 추출
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


# TODO: 객체의 중심과 반지름을 구해 프레임 위에 overlay
    contours, _ = cv2.findContours(
        mask,        
        cv2.RETR_EXTERNAL,       
        cv2.CHAIN_APPROX_SIMPLE 
    
    )

    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        M = cv2.moments(largest_contour)
            
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            cX, cY = int(x), int(y)
            
        centroid = (cX, cY)
            
        cv2.circle(frame, centroid, int(radius), (255,255,0), 3)
        cv2.circle(frame, centroid, 5, (255,255,0), -1)
    cv2.imshow("GreenBall Tracking", frame)
    cv2.imshow("Mask", mask)

cap.release()
cv2.destroyAllWindows()




# TODO: 객체의 중심과 반지름을 구해 프레임 위에 overlay