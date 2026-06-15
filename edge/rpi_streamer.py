#!/usr/bin/env python3
"""
rpi_streamer.py — Raspberry Pi 4B veri kaynağı (stream source)
==============================================================
Pi'nin projedeki rolü: su altı verisini (gelecekte STEREO kamera) yakalayıp
real-time Jetson Nano'ya aktarmak. Elimizde stereo kamera olmadığı için Pi
şu an kamerasız çalışır ve "boş ekran" karesi gönderir — ama YAZILIMSAL OLARAK
HAZIRDIR: stereo kamera takıldığı an otomatik olarak onu kullanır.

Tasarım:
  • Kamera soyutlaması: StereoCamera (gerçek) | BlankSource (fallback)
  • Kamera yoksa bile Jetson'a kare gönderir → "Pi veri gönderiyor" doğrulanır
  • Otomatik yeniden bağlanma (Jetson kapalıysa bekler, açılınca bağlanır)
  • Heartbeat ile canlılık bildirimi
  • Sadece cv2 + numpy + stdlib (Python 3.6 / Raspberry Pi OS uyumlu)

KULLANIM
--------
  # Otomatik (kamera varsa kullanır, yoksa boş kare):
  python3 rpi_streamer.py --jetson 192.168.1.101 --port 9100

  # Boş kareyi zorla (kamera test etmeden):
  python3 rpi_streamer.py --jetson 192.168.1.101 --blank

  # Belirli kamera indeksi:
  python3 rpi_streamer.py --jetson 192.168.1.101 --camera 0
"""

import argparse
import json
import socket
import os
import sys
import time

import cv2
import numpy as np

import netframe as nf


# ── Kamera soyutlaması ───────────────────────────────────────────────────────
class VideoFileSource:
    """Bir video dosyasını 'SAHTE KAMERA' gibi sunar (sona gelince başa sarar).
    Su altı videosu → Pi → Jetson C111 → UI demosu için ideal — gerçek
    su altı görüntüsünün canlı işlenişini gösterir."""

    def __init__(self, path, width=640, height=480):
        self.path = path
        self.w, self.h = width, height
        self.cap = cv2.VideoCapture(path)
        self.ok = self.cap.isOpened()

    def read(self):
        if not self.ok:
            return None
        ret, frame = self.cap.read()
        if not ret:                       # videonun sonu → başa sar (loop)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret:
                return None
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h))
        return frame

    def label(self):
        return "video:%s" % os.path.basename(self.path)

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


class StereoCamera:
    """Gerçek kamera kaynağı. Stereo: tek geniş kare (yan-yana) ya da iki cihaz.
    Stereo kamera takıldığında bu sınıf onu otomatik açar."""

    def __init__(self, index=0, width=640, height=480):
        self.index = index
        self.cap = cv2.VideoCapture(index)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ok = self.cap.isOpened()

    def read(self):
        if not self.ok:
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def label(self):
        return "stereo-cam[%d]" % self.index

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


class Picamera2Source:
    """Bookworm CSI kamera kaynağı (libcamera/picamera2).
    Bookworm'da cv2.VideoCapture CSI kamerayı açamaz; picamera2 standart yoldur.
    'RGB888' formatı numpy'de BGR sırasında döner → cv2 ile doğrudan kullanılır."""

    def __init__(self, width=640, height=480):
        from picamera2 import Picamera2
        self.picam2 = Picamera2()
        cfg = self.picam2.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"})
        self.picam2.configure(cfg)
        self.picam2.start()
        time.sleep(1.0)   # sensör ısınması
        self.ok = True

    def read(self):
        try:
            return self.picam2.capture_array()   # BGR (RGB888 → numpy BGR)
        except Exception:
            return None

    def label(self):
        return "picamera2"

    def release(self):
        try:
            self.picam2.stop()
        except Exception:
            pass


class BlankSource:
    """Kamera yokken 'boş ekran' kaynağı — Pi'nin veri gönderdiğini kanıtlar.
    Stereo kamera alınana kadar yazılımsal yer tutucu."""

    def __init__(self, width=640, height=480):
        self.w = width
        self.h = height
        self._n = 0

    def read(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (18, 18, 22)  # koyu gri-mavi
        self._n += 1
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "RASPBERRY PI 4B",
            "STEREO KAMERA YOK - yazilimsal hazir",
            "frame #%d   %s" % (self._n, ts),
        ]
        y = self.h // 2 - 30
        for i, ln in enumerate(lines):
            color = (0, 200, 255) if i == 0 else (160, 160, 160)
            scale = 0.7 if i == 0 else 0.5
            cv2.putText(img, ln, (24, y + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        # köşede canlılık göstergesi (yanıp sönen nokta)
        if (self._n // 5) % 2 == 0:
            cv2.circle(img, (self.w - 24, 24), 7, (0, 230, 120), -1)
        return img

    def label(self):
        return "blank-source"

    def release(self):
        pass


def open_source(args):
    """Kaynak seç: --video (sahte kamera) → --blank → CSI → USB → boş.
    --usb ile picamera2'yi atlayıp doğrudan USB."""
    if args.video:
        src = VideoFileSource(args.video, args.width, args.height)
        if src.ok:
            print("[rpi] Kaynak: VİDEO (sahte kamera) → %s" % args.video)
            return src
        print("[rpi] Video açılamadı: %s → BOŞ EKRAN" % args.video)
        return BlankSource(args.width, args.height)

    if args.blank:
        print("[rpi] Kaynak: BOŞ EKRAN (zorlandı)")
        return BlankSource(args.width, args.height)

    # 1) CSI kamera (picamera2) — otomatik dene
    if not args.usb:
        try:
            src = Picamera2Source(args.width, args.height)
            print("[rpi] Kaynak: picamera2 (CSI) — OTOMATİK ALGILANDI (%dx%d)"
                  % (args.width, args.height))
            return src
        except Exception as e:
            print("[rpi] CSI kamera yok (%s) → USB deneniyor..." % e)

    # 2) USB/V4L2 kamera
    cam = StereoCamera(args.camera, args.width, args.height)
    if cam.ok:
        print("[rpi] Kaynak: USB kamera index=%d — OTOMATİK ALGILANDI (%dx%d)"
              % (args.camera, args.width, args.height))
        return cam
    cam.release()

    # 3) Hiç kamera yok → boş ekran
    print("[rpi] Kamera bulunamadı → BOŞ EKRAN (kamera takıp yeniden başlat).")
    return BlankSource(args.width, args.height)


# ── Akış döngüsü ─────────────────────────────────────────────────────────────
def stream_once(args, source):
    """Jetson'a bağlan ve bağlantı koparana kadar kare gönder. True=temiz kapanış."""
    try:
        sock = nf.make_tcp_client(args.jetson, args.port, timeout=5.0)
    except Exception as e:
        return False, "bağlanılamadı: %s" % e

    print("[rpi] Jetson'a bağlandı: %s:%d" % (args.jetson, args.port))
    # El sıkışma: kim olduğumuzu bildir
    hello = {"role": "rpi-streamer", "source": source.label(),
             "fps": args.fps, "width": args.width, "height": args.height}
    nf.send_msg(sock, nf.T_META, json.dumps(hello).encode())

    interval = 1.0 / max(args.fps, 1)
    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    last_hb = 0.0
    sent = 0
    try:
        while True:
            t0 = time.time()
            frame = source.read()
            if frame is None:
                # kamera koptu → boşa düş ki akış devam etsin
                source = BlankSource(args.width, args.height)
                frame = source.read()

            ok, buf = cv2.imencode(".jpg", frame, jpeg_params)
            if ok:
                payload = nf.encode_frame_payload(0, time.time(), buf.tobytes())
                nf.send_msg(sock, nf.T_FRAME, payload)
                sent += 1

            # saniyede bir heartbeat (durum/telemetri)
            if t0 - last_hb >= 1.0:
                hb = {"source": source.label(), "frames_sent": sent,
                      "ts": time.time()}
                nf.send_msg(sock, nf.T_HEARTBEAT, json.dumps(hb).encode())
                last_hb = t0

            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)
    except (ConnectionError, OSError) as e:
        return False, "bağlantı koptu: %s" % e
    finally:
        try:
            sock.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Raspberry Pi stream source")
    ap.add_argument("--jetson", required=True, help="Jetson Nano IP'si")
    ap.add_argument("--port", type=int, default=9100, help="Jetson alıcı portu")
    ap.add_argument("--camera", type=int, default=0, help="USB/V4L2 kamera indeksi")
    ap.add_argument("--video", default=None, help="video dosyası yolu (sahte kamera, döngüde)")
    ap.add_argument("--usb", action="store_true", help="picamera2'yi atla, doğrudan USB kamera")
    ap.add_argument("--blank", action="store_true", help="boş ekranı zorla (kamera arama)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--quality", type=int, default=80, help="JPEG kalitesi")
    ap.add_argument("--retry", type=float, default=3.0, help="yeniden bağlanma (sn)")
    args = ap.parse_args()

    source = open_source(args)
    print("[rpi] Hedef Jetson: %s:%d  | FPS=%d  | otomatik yeniden bağlanma=%ss"
          % (args.jetson, args.port, args.fps, args.retry))
    try:
        while True:
            ok, msg = stream_once(args, source)
            print("[rpi] %s  -> %.1fs sonra tekrar denenecek" % (msg, args.retry))
            time.sleep(args.retry)
    except KeyboardInterrupt:
        print("\n[rpi] Durduruldu.")
    finally:
        source.release()


if __name__ == "__main__":
    main()
