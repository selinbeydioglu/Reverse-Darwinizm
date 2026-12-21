# Mreme / Meme Mirror

A real-time pose detection application built with Python, OpenCV, and MediaPipe that displays specific monkey memes based on your body poses. The app uses computer vision to instantly detect and match four distinct states: Staring (neutral), Thinking (hand on mouth), Pointing (finger up), and Shocked (open mouth), displaying the corresponding monkey meme template in real-time.

<p align="center">
  <img src="memes/staring.jpg" width="180" />
  <img src="memes/thinking.jpg" width="180" />
  <img src="memes/pointing.jpg" width="180" />
  <img src="memes/shocked.jpg" width="180" />
</p>

## Features

- Real-time pose detection using MediaPipe Holistic
- Automatic monkey meme matching based on detected poses
- Multiple display modes (split view, side-by-side, picture-in-picture)
- Screenshot and video recording capabilities
- Face overlay onto monkey meme templates
- Vertical mode for social media export

## Supported Poses

| Pose | How to Trigger |
|------|----------------|
| Staring | Default state - just look at the camera |
| Thinking | Touch your finger to your chin |
| Pointing | Point your finger above your head |
| Shocked | Open your mouth wide |

## Requirements

- Python 3.11+
- Computer with a webcam
- Libraries in requirements.txt

## Setup and running program

First, clone the repo
```bash
git clone https://github.com/yourusername/mreme.git
cd mreme
```

Install necessary dependencies
```bash
pip install -r requirements.txt
```

Run program
```bash
python main.py
```

## Controls

| Key | Function |
|-----|----------|
| Q | Quit |
| H | Show/hide help overlay |
| S | Take screenshot |
| R | Start/stop video recording |
| G | Export GIF frames |
| F | Toggle fullscreen |
| P | Pause |
| M | Meme-only view |
| B | Side-by-side view |
| I | Picture-in-picture mode |
| V | Vertical mode (9:16 aspect ratio) |
| W | Toggle watermark |
| A | Toggle face overlay on meme |
| Z | Toggle face zoom |
| N | Toggle smooth transitions |
| C | Switch camera |
| ←/→ | Manually cycle through memes |
| ↑ | Return to auto-detection |

## Makine öğrenmesi ile poz tanıma

Ortak özellik hesabı `ozellikler.py` içindedir. Göz dış köşeleri arası mesafe
yüz ölçeği olarak kullanılır. Altı özellik ağız açıklığı, el-ağız uzaklığı,
buruna göre işaret parmağı yüksekliği, parmak yönünün dikliği, kapalı parmak
oranı ve elin bulunup bulunmadığıdır. Diklik ve kapalı parmak oranı zaten
boyutsuzdur. El yoksa el özellikleri sıfır ve el_var sıfır olarak kaydedilir.

Proje klasöründe terminal açıp şu adımları uygulayın.

1. Bağımlılıkları kurun: `python -m pip install -r requirements.txt`
2. Eğitim verisini toplayın: `python topla.py --session gun1`
3. Başka bir gün veya kişiyle test verisi toplayın: `python topla.py --session gun2`
4. Eğitin: `python egit.py --test-session gun2`
5. Canlı uygulamayı açın: `python main.py`

Kamera penceresinde 1 Staring, 2 Thinking, 3 Pointing, 4 Shocked
etiketini kaydeder. Q ile çıkılır. Her tuş olayı bir örnek kaydeder.
Her sınıftan yaklaşık 300-500 örnek hedefleyin. Pozları, ışığı ve mesafeyi
çeşitlendirin. Test oturumunu toplam verinin yaklaşık %20'si olacak şekilde
planlayın. Eğitim kodu belirtilen oturumu tamamen test için ayırır. Diğer oturumlarda Stratified 5-Fold Cross Validation uygulanır.

Sonuçlar `sonuclar/karsilastirma.csv` ve `sonuclar/confusion_matrix.png`
dosyalarına, model `model.joblib` dosyasına yazılır. Model, süre hedefini karşılayan modeller arasında 5-Fold makro F1 ortalamasına göre, eşitlikte tahmin süresine göre seçilir. Süre yalnızca model tahminini ölçer.
Kat sonuçları fold_sonuclari.csv, seçilen modelin öğrenme eğrisi
learning_curve.png ve learning_curve.csv, ayrı test sonuçları test_ozet.csv
ve sinif_raporu.csv dosyalarına yazılır. Öğrenme eğrisinde eğitim ve doğrulama
F1 değerleri arasındaki fark aşırı öğrenme açısından incelenebilir.
Aynı oturumdaki kareler birbirine benzeyebilir. Kişi kimlikleri kaydedilmediği
için katlar kişi bazında ayrılmamıştır ve doğrulama sonuçları iyimser olabilir.
Ayrı test oturumu model seçiminde kullanılmaz.

MediaPipe import hatası devam ediyorsa önce
`python -c "import mediapipe as mp; print(mp.solutions.holistic.Holistic)"`
ile kontrol edin. Kamera erişimi için `python camera_test.py` çalıştırılabilir.
