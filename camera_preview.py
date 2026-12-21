import argparse
import cv2
from kamera_ayarlari import configure_camera, describe_camera

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=["dshow", "msmf"], default="dshow")
parser.add_argument("--index", type=int, default=0)
parser.add_argument("--mjpg", action="store_true")
args = parser.parse_args()
backend = cv2.CAP_DSHOW if args.backend == "dshow" else cv2.CAP_MSMF
cap = cv2.VideoCapture(args.index, backend)
try:
    if not cap.isOpened():
        raise SystemExit("Camera could not be opened.")
    configure_camera(cap, mjpg=args.mjpg)
    describe_camera(cap)
    print("Q: quit", flush=True)
    first = True
    failures = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None or not frame.size:
            failures += 1
            if failures >= 10:
                raise SystemExit("Camera stopped delivering frames.")
            continue
        failures = 0
        if first:
            print("Frame:", frame.shape, frame.dtype, "backend:", cap.getBackendName(), flush=True)
            first = False
        cv2.imshow("Camera preview", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
