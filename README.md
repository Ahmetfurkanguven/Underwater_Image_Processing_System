# Underwater Image Processing System (UIEB Benchmark & GPU Grid Search)

Bu proje, su altı görüntülerinin iyileştirilmesi (Underwater Image Enhancement) alanında kullanılmak üzere geliştirilmiş, yüksek performanslı ve modüler bir GPU Görüntü İşleme ve Analiz Sistemidir. TÜBİTAK 2209-A kapsamında desteklenen araştırmalar doğrultusunda inşa edilmiştir.

## 📦 `uwenhance` — pip ile kurulabilir paket

Tezdeki en iyi ("Ours"/C111) pipeline, GPU/torch gerektirmeyen, ROV/AUV üzerinde çalışabilen bağımsız bir kütüphane olarak paketlenmiştir:

```bash
pip install "git+https://github.com/Ahmetfurkanguven/Underwater_Image_Processing_System.git"
```

```python
import cv2
from uwenhance import enhance
from uwenhance.metrics import uiqm, uciqe

out = enhance(cv2.imread("girdi.jpg"))   # Gray-World → CLAHE → Bilateral → DCP
cv2.imwrite("cikti.jpg", out)
print(uiqm(out), uciqe(out))
```

CLI: `uwenhance girdi.jpg -o cikti.jpg --metrics` · Ayrıntı: [`uwenhance/README.md`](uwenhance/README.md)

## 🖥️ Web Arayüz (Kontrol Merkezi)

Proje, pipeline'ı interaktif çalıştırmak ve sualtı aracını canlı izlemek için bir
**FastAPI backend** (`api/`) + **React/Vite frontend** (`ui/`) içerir. İki mod:

- **AI & Pipeline Modu:** UIEB/EUVP veri setlerinden görüntü seçme, C111 pipeline'ını
  ("Ours") çalıştırma ve sonucu FUnIE-GAN · Water-Net · U-Shape Transformer ile
  PSNR/SSIM/UIQM/UCIQE üzerinden karşılaştırma.
- **Donanım (Hardware) Modu:** Jetson Nano / Raspberry Pi 4B üzerinden **canlı kamera
  akışı** (raw + iyileştirilmiş yan yana), örnek video oynatma, cihaz yapılandırma ve
  SSH terminali.

### Çalıştırma

**1) Backend (FastAPI, port 8000):**
```bash
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

**2) Frontend (React/Vite, port 5173):**
```bash
cd ui
npm install
npm run dev
```
Tarayıcıda `http://localhost:5173` açılır (backend `http://localhost:8000`'e bağlanır).

#### Donanım Modu yapılandırması

Cihaz (Jetson / Raspberry Pi) IP ve kullanıcı bilgileri `api/device_config.json`
dosyasından okunur. Bu dosya **kişiseldir ve repoya dahil edilmez** (`.gitignore`);
depoda yalnızca placeholder'lı `api/device_config.example.json` bulunur.

Kendi cihazlarınızı bağlamak için:

```bash
# 1) Örnek dosyayı kopyalayın
cp api/device_config.example.json api/device_config.json   # Windows: copy ...

# 2) device_config.json içindeki alanları kendi kurulumunuza göre düzenleyin
```

Düzenlenecek alanlar (her iki cihaz için):

| Alan | Açıklama |
|------|----------|
| `host` / `eth_ip` | Cihazın IP adresi (ör. `192.168.1.101`) |
| `username` | SSH kullanıcı adı |
| `port` | SSH portu (varsayılan 22) |
| `password` | **Boş bırakın** — kimlik doğrulama SSH anahtarı iledir; ortak anahtarınızın cihazda olduğundan emin olun |

> Backend, `device_config.json` yoksa onu `device_config.example.json`'dan otomatik
> oluşturur; uygulama placeholder değerlerle de çökmeden başlar, ardından dosyayı
> düzenleyip kendi cihazlarınızı tanımlarsınız.

Edge tarafı (Jetson yayın/işleme + Pi streamer + systemd servisleri) `edge/` altındadır;
ayrıntılar [`edge/README.md`](edge/README.md).

## Projenin Amacı
Su altı görüntüleri genellikle bulanıklık, renk sapmaları (özellikle mavi/yeşil ton baskınlığı) ve düşük kontrast sorunları yaşar. Bu proje, klasik görüntü işleme filtrelerinin (DCP, CLAHE, Bilateral, Gray World) PyTorch ve Kornia kütüphaneleri kullanılarak ekran kartı (GPU) üzerinde yüksek hızda çalıştırılmasını sağlar. Ayrıca, literatürdeki önde gelen Derin Öğrenme modelleri (FUnIE-GAN, WaterNet vb.) ile filtre tabanlı sistemlerimizin adil bir şekilde karşılaştırılmasına olanak tanıyan Colab tabanlı bir değerlendirme altyapısı sunar.

## Özellikler

- **GPU Hızlandırmalı Filtreler:** CPU darboğazını aşmak için Kornia tensör tabanlı filtreler geliştirilmiştir.
- **120 Kombinasyonlu Grid Search:** Görüntülere 4 farklı filtrenin tüm olası 24 permütasyonu (sıralaması) ve 5 farklı parametre seti uygulanarak (24 x 5 = 120), görüntü başına en uygun iyileştirme ardışığı tespit edilir. A100/H100 gibi GPU'lar ile binlerce görüntü dakikalar içinde işlenebilir.
- **Akademik Metrikler (Full-Reference & No-Reference):**
  - **Referanslı:** PSNR, SSIM, LPIPS (TorchMetrics ve resmi LPIPS kütüphanesi).
  - **Referanssız:** UCIQE (Renk Kalitesi) ve UIQM (Netlik ve Renklilik), akademik makalelerdeki formülasyonlara birebir sadık kalınarak Python'a geçirilmiştir.
- **Yapay Zeka Karşılaştırması:** `notebooks/` altındaki araçlar sayesinde UIEB veri seti üzerinde kendi Grid Search sonuçlarınızla literatürdeki modelleri otomatik karşılaştırabilir ve dağılım grafiklerini çizebilirsiniz.

## Kurulum ve Çalıştırma

Projeyi lokal bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyin:

1. **Gereksinimleri Yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Veri Setini Hazırlayın:**
   `data/UIEB/raw` klasörüne orijinal bozuk fotoğrafları, `data/UIEB/reference` klasörüne ise temiz referans fotoğrafları ekleyin.

3. **Grid Search Pipeline'ı Çalıştırın:**
   Lokal GPU'nuzu (veya Colab'de) kullanarak Grid Search sistemini başlatmak için:
   ```python
   from src.pipeline.grid_search_gpu import run_grid_search_gpu
   run_grid_search_gpu(
       raw_dir="data/UIEB/raw",
       ref_dir="data/UIEB/reference",
       dataset_name="UIEB",
       batch_size=32
   )
   ```

4. **Colab Entegrasyonu:**
   `notebooks/UIEB_Evaluation_Notebook_Generator.ipynb` dosyasını Google Colab'e yükleyerek, hem Grid Search algoritmamızı hem de FUnIE-GAN ve WaterNet AI modellerini aynı UIEB verisi üzerinden çalıştırıp karşılaştırma raporlarını (`results/` altında CSV ve Grafik olarak) alabilirsiniz.

## Klasör Yapısı
- `uwenhance/` : **pip ile kurulabilen paket** — C111 pipeline + metrikler + CLI (CPU-only).
- `src/` : Ana kaynak kod klasörü (Filtreler CPU+GPU, metrikler, DL modelleri, boru hatları, grid-search).
- `api/` : FastAPI backend (pipeline çalıştırma + donanım/SSH kontrolü).
- `ui/` : React/Vite web arayüzü (AI & Pipeline ve Donanım modları).
- `edge/` : Jetson Nano / Raspberry Pi canlı akış + işleme betikleri ve systemd servisleri.
- `data/` : UIEB ve EUVP gibi veri setlerinin barındırıldığı dizin *(repoya dahil değil; `.gitignore`)*.
- `notebooks/` : Analiz, deney ve Colab jupyter notebook'ları.
- `tests/` : Birim testleri + tez-doğrulama testleri (`pytest`).
- `results/` : Grid search çıktıları, metrik CSV ve grafikleri *(repoya dahil değil)*.

## Testler
Projenin çökmeden çalıştığını doğrulamak için `pytest` kullanabilirsiniz:
```bash
pytest tests/
```
