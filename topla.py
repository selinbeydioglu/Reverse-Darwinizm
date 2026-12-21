"""Kamera görüntüsünden etiketli özellikler toplar."""
import argparse
import csv
from pathlib import Path
import time
import uuid

import cv2
import mediapipe as mp
from kamera_ayarlari import describe_camera
from directshow_aygitlar import video_devices
from ozellikler import FEATURES, LABELS, extract_features

ROOT = Path(__file__).resolve().parent
FIELDS = FEATURES + ["label", "session", "timestamp"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default=None, help="Oturum adı, örn. gun1")
    parser.add_argument("--output", type=Path, default=ROOT / "veri.csv")
    parser.add_argument("--camera-index", type=int, default=None, help="Elle kamera indeksi")
    parser.add_argument("--list-cameras", action="store_true", help="DirectShow kameralarini listele")
    args = parser.parse_args()
    devices = video_devices()
    if args.list_cameras:
        for index, name in enumerate(devices):
            print(index, name)
        return
    if args.camera_index is None:
        matches = [i for i, name in enumerate(devices) if "camo" in name.casefold()]
        if not matches:
            print("Bulunan kameralar:", devices)
            raise SystemExit("Camo bulunamadi. Camo Studio'yu acip telefonu baglayin; --list-cameras ile kontrol edin.")
        args.camera_index = matches[0]
    if not 0 <= args.camera_index < len(devices):
        raise SystemExit("Kamera indeksi gecersiz. --list-cameras ile kontrol edin.")
    print("Secilen kamera:", args.camera_index, devices[args.camera_index], flush=True)
    session = args.session or uuid.uuid4().hex[:12]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists() and args.output.stat().st_size > 0
    if exists:
        with args.output.open(encoding="utf-8", newline="") as f:
            if next(csv.reader(f), []) != FIELDS:
                raise SystemExit("CSV başlığı uyumsuz. Başka bir dosya seçin.")
    print("MediaPipe baslatiliyor...", flush=True)
    detector = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.6, min_tracking_confidence=0.6,
        refine_face_landmarks=True)
    cap = None
    first_frame = None
    backends = (cv2.CAP_DSHOW,)
    for backend in backends:
        print("Kamera deneniyor:", backend, flush=True)
        candidate = cv2.VideoCapture(args.camera_index, backend)
        if candidate.isOpened():
            candidate.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        if candidate.isOpened():
            for _ in range(10):
                ok, frame = candidate.read()
                if ok and frame is not None and frame.size:
                    first_frame = frame
                    break
                time.sleep(0.05)
        if first_frame is not None:
            cap = candidate
            break
        candidate.release()
    if cap is None:
        detector.close()
        raise SystemExit("Secilen kameradan goruntu alinamadi. Camo Studio ve telefon baglantisini kontrol edin.")
    describe_camera(cap)
    print("Kamera goruntusu alindi.", flush=True)
    cv2.namedWindow("Veri toplama", cv2.WINDOW_NORMAL)
    cv2.imshow("Veri toplama", first_frame)
    cv2.waitKey(100)
    print("Oturum:", session, "| 1-4: örnek kaydet, Q: çıkış")
    print("1 Staring | 2 Thinking | 3 Pointing | 4 Shocked")
    counts = dict.fromkeys(LABELS, 0)
    try:
        with args.output.open("a", encoding="utf-8", newline="") as f, \
                detector:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if not exists:
                writer.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or not frame.size:
                    for _ in range(5):
                        time.sleep(0.05)
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size:
                            break
                    else:
                        cap.release()
                        recovered = False
                        for alternative in backends:
                            print("Kamera yeniden deneniyor:", alternative, flush=True)
                            candidate = cv2.VideoCapture(args.camera_index, alternative)
                            if candidate.isOpened():
                                candidate.set(cv2.CAP_PROP_CONVERT_RGB, 1)
                            for _ in range(10):
                                if not candidate.isOpened():
                                    break
                                ok, frame = candidate.read()
                                if ok and frame is not None and frame.size:
                                    cap = candidate
                                    recovered = True
                                    break
                                time.sleep(0.05)
                            if recovered:
                                break
                            candidate.release()
                        if not recovered:
                            print("Kameradan goruntu alinamadi; kayit durdu.", flush=True)
                            break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                features = extract_features(result, w, h)
                cv2.putText(frame, "1-4: save | Q: quit", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.putText(frame, "Face OK" if features else "No face", (10, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.imshow("Veri toplama", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if ord("1") <= key <= ord("4") and features is not None:
                    label = LABELS[key - ord("1")]
                    row = dict(zip(FEATURES, features))
                    row.update(label=label, session=session, timestamp=time.time())
                    writer.writerow(row)
                    f.flush()
                    counts[label] += 1
                    print(label, counts[label], flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

