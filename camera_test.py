import os
import sys

import cv2

print("Python:", sys.executable, flush=True)
print("OpenCV:", cv2.__version__, flush=True)
backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
found = False
for index in range(4):
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        ok = False
        if cap.isOpened():
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    break
        print(f"index={index} backend={backend} frame={bool(ok)}", flush=True)
        cap.release()
        if ok:
            found = True
            break
    if found:
        break
print("Camera OK" if found else "No camera frame received. Check Windows camera access and close other camera apps.")
sys.exit(0 if found else 1)
