import cv2
import mediapipe as mp
import numpy as np
import time

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(model_complexity=1)
connections = mp_pose.POSE_CONNECTIONS

# trails
trail_left = []
trail_right = []
TRAIL_LENGTH = 15

def rgb_cycle(t, speed=2):

    r = int((np.sin(t * speed) + 1) * 127)
    g = int((np.sin(t * speed + 2) + 1) * 127)
    b = int((np.sin(t * speed + 4) + 1) * 127)
    return (b, g, r)

def light_neon_glow(base, blur=15):
    """Lightweight neon glow."""
    glow = cv2.GaussianBlur(base, (0, 0), blur)
    return cv2.addWeighted(base, 1.5, glow, 1.0, 0)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    skeleton = np.zeros((h, w, 3), dtype=np.uint8)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    t = time.time()
    neon = rgb_cycle(t, speed=1.5)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        base = np.zeros_like(skeleton)


        lx, ly = int(lm[15].x * w), int(lm[15].y * h)
        rx, ry = int(lm[16].x * w), int(lm[16].y * h)

        trail_left.append((lx, ly))
        trail_right.append((rx, ry))

        trail_left = trail_left[-TRAIL_LENGTH:]
        trail_right = trail_right[-TRAIL_LENGTH:]


        for i, (tx, ty) in enumerate(trail_left):
            alpha = i / TRAIL_LENGTH
            cv2.circle(base, (tx, ty), 8, (255, 120, 80), int(6 * alpha))

        for i, (tx, ty) in enumerate(trail_right):
            alpha = i / TRAIL_LENGTH
            cv2.circle(base, (tx, ty), 8, (80, 150, 255), int(6 * alpha))

        # bones
        for c in connections:
            x1, y1 = int(lm[c[0]].x * w), int(lm[c[0]].y * h)
            x2, y2 = int(lm[c[1]].x * w), int(lm[c[1]].y * h)
            cv2.line(base, (x1, y1), (x2, y2), neon, 3)

        #  joints
        for landmark in lm:
            x, y = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(base, (x, y), 5, neon, -1)

        skeleton = light_neon_glow(base, blur=12)


    combined = np.hstack((frame, skeleton))

    cv2.imshow("Camera (Left) | Fast Neon Skeleton (Right)", combined)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
