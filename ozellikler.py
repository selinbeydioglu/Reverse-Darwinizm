"""MediaPipe noktalarından eğitim ve canlı tahmin için ortak özellikler."""
import math

FEATURES = ["agiz_acikligi", "el_agiz_uzakligi", "parmak_yuksekligi",
            "parmak_diklik", "kapali_parmak_orani", "el_var"]
LABELS = ["staring", "thinking", "pointing", "shocked"]


def extract_features(results, width, height):
    if results.face_landmarks is None:
        return None
    face = results.face_landmarks.landmark

    def xy(point):
        return (point.x * width, point.y * height)

    def distance(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Göz dış köşeleri arasındaki mesafe yüz ölçeği olarak kullanılır.
    scale = distance(xy(face[33]), xy(face[263]))
    if scale < 1:
        return None
    mouth = xy(face[13])
    mouth_open = distance(mouth, xy(face[14])) / scale
    nose = xy(face[1])
    hands = [h.landmark for h in (results.left_hand_landmarks,
                                 results.right_hand_landmarks) if h is not None]
    if not hands:
        return [mouth_open, 0.0, 0.0, 0.0, 0.0, 0.0]
    hand = min(hands, key=lambda h: distance(xy(h[8]), mouth))
    tip, joint = xy(hand[8]), xy(hand[5])
    length = distance(tip, joint)
    # Diklik, birim yön vektörünün yukarı bileşenidir.
    upright = (joint[1] - tip[1]) / length if length > 1e-6 else 0.0
    # Parmak ucunun bileğe uzaklığı eklemden kısa ise kapalı kabul edilir.
    wrist = xy(hand[0])
    closed = sum(distance(xy(hand[t]), wrist) < distance(xy(hand[t-2]), wrist)
                 for t in (12, 16, 20)) / 3.0
    return [mouth_open, distance(tip, mouth) / scale,
            (nose[1] - tip[1]) / scale, upright, closed, 1.0]
