import cv2
import numpy as np

def clahe_enhance(img, clip_limit=2.0, grid_size=(8, 8)):
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) uygulaması.
    Sualtı görüntülerinin düşük kontrast problemini çözmek amacıyla kullanılır.
    Renk kayması olmaması için işlem yalnızca LAB uzayının L kanalına uygulanır.
    """
    if img is None:
        raise ValueError("clahe_enhance: Görüntü matrisi geçersiz veya bulunumadı.")

    # 1. BGR formattaki orijinal matrisi LAB (Luminance, A-color, B-color) uzayına çeviriyoruz.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # 2. Üç boyutu (L, A, B) birbirinden bağımsız matrisler haline getiriyoruz.
    # L: Parlaklık/Aydınlık, A: Yeşil-Kırmızı ekseni, B: Mavi-Sarı ekseni
    L, A, B = cv2.split(lab)

    # 3. CLAHE operatör nesnesi tanımlanıyor. 
    # clipLimit: Lokal kontrast yükseltilirken, patlamaları ve yapay gürültüyü sınırlayan eşiktir.
    clahe_op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)

    # 4. Gürültü amplifikasyonu önlenmiş bölgesel histogram eşitlemesi salt L kanalına uygulanıyor.
    L_clahe = clahe_op.apply(L)

    # 5. Kontrastı (aydınlığı) düzelmiş yeni L ile, orijinal ve saf kalmış A, B kanallarını birleştiriyoruz.
    lab_clahe = cv2.merge((L_clahe, A, B))

    # 6. Görüntü ekrana basılabilmesi veya diske kaydedilebilmesi için yeniden BGR uzayına çevriliyor.
    enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    return enhanced
