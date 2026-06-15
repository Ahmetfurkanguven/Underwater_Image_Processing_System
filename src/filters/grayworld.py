import cv2
import numpy as np

def gray_world(img):
    """
    Gray-World (Gri-Dünya) algoritması uygulaması.
    Görüntüdeki tüm renk kanallarının ortalamasının nötr (gri) bir 
    değere eşit olması gerektiği varsayımına (hipotezine) dayanır.
    Sualtındaki kırmızı kanal yutulmasını kısmen dengeler.
    """
    # 8-bit sınırlamalarını (taşmaları) engellemek için float formata geçiyoruz
    img_f = img.astype(np.float32)
    B, G, R = cv2.split(img_f)

    # Her renk spektrumu için ayrı ayrı ortalama alıyoruz
    mean_B = B.mean()
    mean_G = G.mean()
    mean_R = R.mean()
    
    # Hedef gri değeri (gray value) dinamik olarak üç kanalın ortalamasından belirliyoruz
    mean_gray = (mean_B + mean_G + mean_R) / 3.0

    # Her kanalı kendi ortalamasından hedeflenen gri değere ölçekliyoruz
    # 1e-8 tamamen siyah piksellerde tanımsızlığı (kapanmayı) engellemek amaçlıdır
    B *= mean_gray / (mean_B + 1e-8)
    G *= mean_gray / (mean_G + 1e-8)
    R *= mean_gray / (mean_R + 1e-8)

    # Ayrıştırılmış ve ölçeklenmiş kanalları birleştirip (merge) orijinal BGR yapısını kuruyoruz
    out = cv2.merge((B, G, R))
    
    # Geçerli piksel aralığı dışına çıkanları kesip standart formata çekiyoruz
    return np.clip(out, 0, 255).astype(np.uint8)
