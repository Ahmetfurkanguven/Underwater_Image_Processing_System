import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Guided Filter (standalone)
# He et al. (2013) — kenar koruyucu yumuşatma, DCP transmisyon refinement için
# ──────────────────────────────────────────────────────────────────────────────
def guided_filter(guide, src, radius=40, eps=1e-3):
    """Guide ve src: tek kanal float [0,1].
    radius : pencere yarıçapı; eps : düzenlileştirme sabiti."""
    guide = guide.astype(np.float32)
    src   = src.astype(np.float32)
    r = int(radius)
    ksize = (2 * r + 1, 2 * r + 1)

    mean_I  = cv2.blur(guide, ksize)
    mean_p  = cv2.blur(src,   ksize)
    mean_Ip = cv2.blur(guide * src, ksize)
    cov_Ip  = mean_Ip - mean_I * mean_p

    mean_II = cv2.blur(guide * guide, ksize)
    var_I   = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.blur(a, ksize)
    mean_b = cv2.blur(b, ksize)
    return mean_a * guide + mean_b


# ──────────────────────────────────────────────────────────────────────────────
# Underwater DCP — kırmızı kanalı hariç tutar (sualtı için optimize)
# ──────────────────────────────────────────────────────────────────────────────
def underwater_dark_channel_prior(img, patch_size=15, omega=0.95, t0=0.1,
                                   use_guided=True, gf_radius=40, gf_eps=1e-3):
    """Sualtına özel Dark Channel Prior.

    Fark: dark channel'da kırmızı kanalı hariç tutulur (sadece B ve G).
    Sualtında kırmızı ışık zaten soğurulmuş olduğundan kırmızıyı dahil
    etmek transmission'ı yanıltır.
    """
    norm = img.astype(np.float32) / 255.0
    bg_only = norm[:, :, :2]                               # B ve G kanalları
    min_bg  = np.min(bg_only, axis=2)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (int(patch_size), int(patch_size)))
    dark    = cv2.erode(min_bg, kernel)

    # Atmospheric light (tüm kanallardan)
    h, w    = dark.shape
    n       = max(int(h * w * 0.001), 1)
    idx     = np.argsort(dark.ravel())[-n:]
    flat    = norm.reshape(-1, 3)
    A       = flat[idx].max(axis=0)

    # Transmission: sadece B ve G normalize ile
    norm_A  = norm / np.maximum(A, 1e-6)
    transmission = 1.0 - omega * cv2.erode(np.min(norm_A[:, :, :2], axis=2), kernel)

    if use_guided:
        gray         = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        transmission = guided_filter(gray, transmission, gf_radius, gf_eps)

    transmission = np.clip(transmission, t0, 1.0)[:, :, None]
    recovered    = (norm - A) / transmission + A
    return (np.clip(recovered, 0, 1) * 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# Orijinal DCP implementasyonu (aşağıda korunuyor)
# ──────────────────────────────────────────────────────────────────────────────

# ---------------- DARK CHANNEL ----------------
def get_dark_channel(img, patch=15):
    """
    Dark Channel (Karanlık Kanal) Prior Hesabı.
    Temel varsayım: Sis veya su etkisinin az olduğu bölgelerde, RGB
    kanallarının en az birisinde parlaklık sıfıra çok yakındır.
    """
    patch = int(patch)
    if patch < 3:
        patch = 3
    if patch % 2 == 0:
        patch += 1

    # B, G, R kanallarındaki minimum değer piksel bazında seçilir
    # Erozyon (erode) işlemi ile patch boyutu kadar alandaki en karanlık piksel komşuluğa yayılır
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(np.min(img, axis=2), kernel)
    return dark


# ---------------- ATMOSPHERIC LIGHT ----------------
def estimate_atmospheric_light(img, dark, top_percent=0.001):
    """
    Arka aydınlatmayı (Atmosferik Işık - A) tahmin etme.
    Görüntüdeki en puslu/sisli alanı baz alarak referans aydınlık seviyesini belirler.
    """
    h, w = dark.shape
    # Görüntünün en parlak %0.1'lik kısmı seçilir
    num = max(1, int(h * w * top_percent))

    flat_dark = dark.reshape(-1)
    flat_img = img.reshape(-1, 3)

    # En yüksek skora sahip pikseller sıralanarak indisleri çekilir
    idx = np.argpartition(flat_dark, -num)[-num:]
    
    # Bu bölgelerdeki gerçek RGB piksellerinin ortalaması 'A' olarak döner
    A = np.mean(flat_img[idx], axis=0)
    return A.astype(np.float32)


# ---------------- TRANSMISSION ----------------
def estimate_transmission(img, A, patch=15, omega=0.95):
    """
    İletim (Transmission) Haritası Hesabı.
    Işığın izleyiciye ne kadarının ulaşıldığını gösterir.
    omega: Sis/pus gidermeyi kontrol eder. %100 silinmesini önler (doğallık için).
    """
    # Görüntü atmosferik ışığa göre normalize edilir
    norm = img / (A[None, None, :] + 1e-6)
    dark_norm = get_dark_channel(norm, patch)
    
    # İletim formülü uygulanır
    t = 1 - omega * dark_norm
    return np.clip(t, 0.05, 1).astype(np.float32)


# ---------------- SAFE GUIDED OR GAUSSIAN ----------------
def refine_transmission(img, t, radius=40, eps=1e-3):
    """
    İletim haritasındaki kaba ve blok blok yapıyı (halo etkisini) 
    ortadan kaldırmak için kenar koruyucu yumuşatma uygular. 
    """
    # 1) RADIUS SINIRI (Programın çökmemesi için güvenlik)
    if radius is None:
        radius = 40
    radius = int(radius)

    if radius < 3:
        radius = 3
    if radius % 2 == 0:
        radius += 1
    radius = min(radius, 51)   # Bellek taşmasını ENGELLİYOR

    # 2) Görüntüyü rehber olarak kullanmak için Gri uzaya geçiş
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.

    # 3) Guided Filter denenir, sistemde yoksa Gauss filtresi yedek olarak koşulur
    try:
        return cv2.ximgproc.guidedFilter(gray, t, radius, eps)
    except:
        # *YEDEK PLAN: GAUSSIAN*
        return cv2.GaussianBlur(t, (radius, radius), 0)


# ---------------- RADIANCE RECOVERY ----------------
def recover_radiance(img, t, A, t0=0.1):
    """
    Son Aşama: Radyans Geri Kazanımı.
    Sisten ve su yutulmasından (attenuation) tamamen arındırılmış temiz görüntüyü hesaplar.
    """
    # Sıfıra bölmeyi engellemek için iletimin bir minimum sınırı (t0) vardır
    t = np.maximum(t, t0)
    
    # Ters inversiyon formülü (Radyans geri alım matematiği)
    J = (img.astype(np.float32) - A) / t[..., None] + A
    
    return np.clip(J, 0, 255).astype(np.uint8)


# ---------------- MAIN FUNCTION ----------------
def dcp_enhance(img, patch_size=15, omega=0.95, t0=0.1,
                use_guided=True, gf_radius=40, gf_eps=1e-3):
    """
    DCP + Guided Filter — saçılma/sis giderme.

    Bu fonksiyon, tezdeki sonuçları üreten kanonik referans
    (underwater_enhancer/filters.py :: dark_channel_prior) ile BİREBİR aynıdır.
    Böylece arayüz, grid-search ve DL karşılaştırması aynı çıktıyı üretir.

    Önemli noktalar (eski sürümden farkları):
      • Atmosferik ışık: en parlak %0.1 dark-channel pikselinin MAX'ı
        (eskiden mean kullanılıyordu → tutarsızlık).
      • Transmisyon refinement: He et al. (2013) standalone guided_filter
        (cv2.blur tabanlı), cv2.ximgproc'a bağımlı DEĞİL.
      • Transmisyon clip aralığı: [t0, 1.0].
    """
    norm = img.astype(np.float32) / 255.0

    # 1. Dark channel (tüm kanallar üzerinden lokal min)
    min_channels = np.min(norm, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(patch_size), int(patch_size)))
    dark = cv2.erode(min_channels, kernel)

    # 2. Atmosferik ışık: en parlak %0.1 dark-channel pikselinin MAX'ı
    h, w = dark.shape
    n = max(int(h * w * 0.001), 1)
    idx = np.argsort(dark.ravel())[-n:]
    A = norm.reshape(-1, 3)[idx].max(axis=0)        # (3,) BGR

    # 3. Ham transmisyon
    dark_norm = cv2.erode(np.min(norm / np.maximum(A, 1e-6), axis=2), kernel)
    transmission = 1.0 - omega * dark_norm

    # 4. Guided Filter ile refine (DCP'nin iç adımı)
    if use_guided:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        transmission = guided_filter(gray, transmission, gf_radius, gf_eps)

    transmission = np.clip(transmission, t0, 1.0)[:, :, None]

    # 5. Radyans geri kazanımı
    recovered = (norm - A) / transmission + A
    return (np.clip(recovered, 0, 1) * 255).astype(np.uint8)
