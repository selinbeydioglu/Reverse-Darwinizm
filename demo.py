"""Poz modelini canlı kamerada veya kayıtlı eğitim örneklerinde gösterir."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import cv2
import numpy as np

from ozellikler import FEATURES, LABELS, extract_features

ROOT = Path(__file__).resolve().parent


def fit_image(image, width, height):
    """Görüntüyü kırpmadan ve esnetmeden alana yerleştirir."""
    panel = np.full((height, width, 3), 22, dtype=np.uint8)
    if image is None or image.size == 0:
        return panel
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, min(width, round(w * scale)))
    new_h = max(1, min(height, round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA
                         if scale < 1 else cv2.INTER_LINEAR)
    x, y = (width - new_w) // 2, (height - new_h) // 2
    panel[y:y + new_h, x:x + new_w] = resized
    return panel


def demo_canvas(frame, meme, label):
    canvas = np.full((390, 960, 3), 15, dtype=np.uint8)
    canvas[48:368, 12:472] = fit_image(frame, 460, 320)
    canvas[48:368, 488:948] = fit_image(meme, 460, 320)
    cv2.putText(canvas, f"POZ: {label.upper()}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 230, 100), 2, cv2.LINE_AA)
    cv2.putText(canvas, "MEME", (488, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (230, 230, 230), 2, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--backend", choices=["dshow", "msmf"], default="dshow")
    parser.add_argument("--mjpg", action="store_true")
    parser.add_argument("--sample", action="store_true", help="Kamerayı açmadan eğitim örneklerini dene")
    args = parser.parse_args()
    saved = joblib.load(ROOT / "model.joblib")
    if saved["features"] != FEATURES:
        raise SystemExit("Model özellikleri uyumsuz.")
    model = saved["model"]
    if args.sample:
        data = pd.read_csv(ROOT / "veri.csv")
        data = data[data.session != "test_arkadas"]
        sample = data.groupby("label", sort=False).head(3)
        result = sample[["label"]].copy()
        result["tahmin"] = model.predict(sample[FEATURES])
        print(result.to_string(index=False))
        print("Bu kontrol eğitim örnekleriyle yapılır; test başarısı ölçmez.")
        return

    import mediapipe as mp
    from directshow_aygitlar import video_devices

    index = args.camera_index
    if index is None:
        devices = video_devices()
        matches = [i for i, name in enumerate(devices) if "camo" in name.casefold()]
        if not matches:
            raise SystemExit(f"Camo bulunamadı. Kameralar: {devices}. --camera-index kullanabilirsin.")
        index = matches[0]
    backend = cv2.CAP_DSHOW if args.backend == "dshow" else cv2.CAP_MSMF
    cap = cv2.VideoCapture(index, backend)
    try:
        if not cap.isOpened():
            raise SystemExit("Kamera açılamadı. Camo Studio bağlantısını ve kamera indeksini kontrol et.")
        if args.mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        memes = {label: cv2.imread(str(ROOT / "memes" / f"{label}.jpg")) for label in LABELS}
        print(f"Kamera {index} | {args.backend} | Q: çıkış", flush=True)
        cv2.namedWindow("Poz demo", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("Poz demo", 960, 390)
        with mp.solutions.holistic.Holistic(
            min_detection_confidence=0.6, min_tracking_confidence=0.6,
            refine_face_landmarks=True
        ) as detector:
            failures = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 20:
                        raise SystemExit("Kamera kare göndermiyor. Başka backend veya indeks dene.")
                    continue
                failures = 0
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                features = extract_features(result, w, h)
                label = "Yuz bulunamadi"
                if features is not None:
                    label = str(model.predict(pd.DataFrame([features], columns=FEATURES))[0])
                cv2.imshow("Poz demo", demo_canvas(frame, memes.get(label), label))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
