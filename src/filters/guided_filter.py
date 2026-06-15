import cv2
import numpy as np

def guided_filter(I, p, radius=8, eps=1e-3):
    """
    Guided Filter (Rehber Filtre) Yönlendirici Fonksiyonu.
    Görüntüyü yumuşatırken kenarları korumak (edge-preserving) amacıyla kullanılır.
    I: Rehber (Guide) Görüntü
    p: Filtrelenecek (Target) Görüntü
    radius: Etki penceresinin (kernel) yarıçapı
    eps (epsilon): Düzenleme (regularization) parametresi. Düşük değerler kenarları daha çok korur.
    """
    I = I.astype(np.float32)
    p = p.astype(np.float32)

    # Eğer filtrelenecek görüntü renkli ise (3 Kanallı BGR)
    if len(p.shape) == 3:  
        q = np.zeros_like(p)
        # Her renk kanalını (R, G, B) sırayla kanallar arası sızıntı yapmadan filtreler
        for c in range(3):
            q[:, :, c] = guided_filter_single(I[:, :, c], p[:, :, c], radius, eps)
        return q.astype(np.uint8)
    else:
        # Eğer tek kanallıysa (örn. İletim/Transmission haritası) doğrudan filtreler
        return guided_filter_single(I, p, radius, eps).astype(np.uint8)

def guided_filter_single(I, p, radius, eps):
    """
    Guided Filter'ın belkemiği olan tek kanallı lokal lineer uyum fonksiyonu.
    Matematiksel olarak: q_i = a_k * I_i + b_k
    """
    # He et al. (2010): pencere boyutu (2r+1)x(2r+1) olmalıdır.
    # radius doğrudan ksize olarak kullanılırsa pencere yarı boyutlu olur — düzeltildi.
    ksize = (2 * radius + 1, 2 * radius + 1)

    # 1. Ortalamalar Hesaplanır: I'nın, P'nin ve I*P'nin lokal ortalamaları
    mean_I  = cv2.boxFilter(I,     -1, ksize)
    mean_p  = cv2.boxFilter(p,     -1, ksize)
    mean_Ip = cv2.boxFilter(I * p, -1, ksize)

    # 2. Kovaryans ve Varyans Hesaplanır (İstatistiksel ilişkinin bulunması)
    cov_Ip = mean_Ip - mean_I * mean_p
    var_I  = cv2.boxFilter(I * I, -1, ksize) - mean_I * mean_I

    # 3. Lokal lineer katsayılar (a ve b) minimum ardıl hata (least squares) formülüyle bulunur
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    # 4. Katsayılar gürültüyü engellemek için kendi içerisinde yumuşatılır
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)

    # 5. q = a * I + b formülüyle pikseller sonuca dökülür
    return mean_a * I + mean_b
