# Edge — Jetson Nano ↔ Raspberry Pi Haberleşme & İşleme

Gömülü cihazlarda (Jetson Nano + Raspberry Pi 4B) çalışan cihaz-tarafı kod.
**PC yalnızca gözlemcidir**; asıl işlem Jetson Nano'da gerçekleşir.

## Mimari

```
  ┌────────────────────┐                 ┌──────────────────────────┐
  │  Raspberry Pi 4B   │  TCP (JPEG akış) │     Jetson Nano          │
  │  rpi_streamer.py   │ ───────────────▶ │  jetson_processor.py     │
  │                    │   port 9100      │                          │
  │  • stereo kamera   │                  │  A) Pi akış ALICISI      │
  │    (gelecekte)     │                  │     → "bağlantı sağlandı" │
  │  • şimdi: BOŞ EKRAN │                  │  B) KENDİ 2 kamerası      │
  │    (yazılımsal hazır)│                 │     → C111 pipeline       │
  └────────────────────┘                  │  C) HTTP gözlemci :8080   │
                                           │  D) telemetri kancası     │
                                           └────────────┬─────────────┘
                                                        │ HTTP /status, /*.mjpg
                                                        ▼
                                           ┌──────────────────────────┐
                                           │  PC (gözlemci)            │
                                           │  FastAPI proxy + React UI │
                                           │  /api/hardware/pipeline-  │
                                           │   status                  │
                                           └──────────────────────────┘
```

### Roller
| Cihaz | Rol | Şimdi | Gelecek (stereo kamera) |
|-------|-----|-------|--------------------------|
| **Raspberry Pi 4B** | Veri kaynağı | Boş ekran karesi gönderir (link kanıtı) | Stereo su altı akışı → Jetson |
| **Jetson Nano** | İşleyici | Kendi 2 kamerasından C111 + Pi alıcısı | Pi'den stereo veri + C111 + telemetri |
| **PC** | Gözlemci | Link + canlı C111 feed + metrik izler | aynı |

> Pi kamerasız bile **veri gönderir** → "Pi veri gönderiyor" doğrulanır.
> Stereo kamera takıldığında `rpi_streamer.py` onu otomatik kullanır
> (kod değişikliği gerekmez) — yazılımsal olarak hazırdır.

---

## Dosyalar
| Dosya | Cihaz | Görev |
|-------|-------|-------|
| `link_check.py` | her ikisi | Ağ linki doğrulama (ping/RTT/throughput/saat) |
| `netframe.py` | her ikisi | Ortak çerçeve protokolü (stdlib) |
| `pipeline_c111.py` | Jetson | Tezdeki C111 pipeline (torch'suz, cv2+numpy) |
| `metrics_lite.py` | Jetson | Canlı UIQM/UCIQE (referanssız) |
| `rpi_streamer.py` | Pi | Kamera/boş-ekran → Jetson akışı |
| `jetson_processor.py` | Jetson | Pi alıcısı + C111 + HTTP gözlemci |

Bağımlılık: `cv2` + `numpy` + stdlib. **torch gerekmez.** Python 3.6+ (JetPack 4.x).

---

## Kurulum (PC'den cihazlara kopyala)
```bash
# Jetson'a:
scp edge/netframe.py edge/pipeline_c111.py edge/metrics_lite.py \
    edge/jetson_processor.py edge/link_check.py  ahmet@192.168.1.101:~/edge/
# Pi'ye:
scp edge/netframe.py edge/rpi_streamer.py edge/link_check.py  pi@192.168.1.102:~/edge/
```

## Çalıştırma

### 1) Link doğrulama (önce bunu yap)
```bash
# Jetson'da:   python3 link_check.py serve --port 9999
# Pi'de:       python3 link_check.py check --peer 192.168.1.101 --port 9999
```
Tüm satırlar `[PASS]` ve "LINK KUSURSUZ" görmelisin.

### 2) Jetson işleyici
```bash
# Jetson'da:
python3 jetson_processor.py --cam0 0 --cam1 1 --rpi-port 9100 --http-port 8080
#   --no-cameras   → sadece Pi alıcısı (kamera yokken)
#   --cam0 "nvarguscamerasrc ! ..."  → CSI kamera için GStreamer pipeline
```

### 3) Raspberry Pi akışı
```bash
# Pi'de:
python3 rpi_streamer.py --jetson 192.168.1.101 --port 9100
#   --blank        → boş ekranı zorla (kamera test etmeden)
#   --camera 0     → belirli kamera; stereo takılınca otomatik kullanılır
```

### 4) PC gözlemci
1. `api/device_config.json` içinde `jetson.host` = gerçek Jetson IP'si olsun.
2. PC backend + UI'yi başlat (masaüstü `.bat`).
3. **Hardware & Streams** sekmesi:
   - **Pi → Jetson**: "Veri akıyor" + kaynak (`blank-source`/kamera) + FPS
   - **CAM 0/1 — C111 canlı**: işlenmiş canlı görüntü + UIQM/UCIQE overlay
   - Jetson işleyici kapalıysa başlatma komutu gösterilir.

PC, Jetson'un `:8080/status` ve `:8080/*.mjpg` uçlarını okur (tek origin
proxy + doğrudan MJPEG). Tarayıcının cihaz ağına erişimi olması gerekir.

---

## (Opsiyonel) systemd ile otomatik başlatma
`/etc/systemd/system/jetson-processor.service` (Jetson):
```ini
[Unit]
Description=Jetson C111 processor + observer
After=network-online.target
[Service]
ExecStart=/usr/bin/python3 /home/ahmet/edge/jetson_processor.py --cam0 0 --cam1 1
Restart=always
User=ahmet
[Install]
WantedBy=multi-user.target
```
`/etc/systemd/system/rpi-streamer.service` (Pi):
```ini
[Unit]
Description=RPi stream source
After=network-online.target
[Service]
ExecStart=/usr/bin/python3 /home/pi/edge/rpi_streamer.py --jetson 192.168.1.101
Restart=always
User=pi
[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl enable --now jetson-processor   # Jetson
sudo systemctl enable --now rpi-streamer        # Pi
```

---

## Gerçek donanım kontrol listesi
- [ ] İki cihaz aynı LAN'da, `device_config.json` IP'leri doğru
- [ ] `link_check` → tüm PASS
- [ ] Jetson'da `jetson_processor.py` çalışıyor (`:8080/status` yanıt veriyor)
- [ ] Pi'de `rpi_streamer.py` çalışıyor → UI'de "Veri akıyor"
- [ ] Jetson kameraları takılı → "CAM 0/1 C111 canlı" görüntü geliyor
- [ ] (gelecek) telemetri: `jetson_processor.forward_telemetry()` doldurulacak

## Doğrulama durumu (PC loopback)
Tüm zincir PC üzerinde test edildi ✓
`rpi_streamer (boş) → jetson_processor → backend proxy`:
`reachable=True, rpi_link.connected=True, source=blank-source, fps≈15`.
C111 pipeline edge kopyası tezle birebir (766_img_ → SSIM=0.969, UIQM=1.674).
