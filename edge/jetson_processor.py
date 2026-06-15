#!/usr/bin/env python3
"""
jetson_processor.py — Jetson Nano işleyici + gözlemci sunucusu
==============================================================
Jetson'un projedeki rolü iki ayaklıdır:

  A) Pi-akış ALICISI:  Raspberry Pi'den (rpi_streamer) gelen kareleri alır.
       → "Pi'den veri alınıyor / bağlantı sağlandı" feedback'i üretir.
       (Stereo kamera geldiğinde gerçek su altı verisi buradan akacak.)

  B) KENDİ kameralarıyla işleme:  Jetson'a takılı 2 kameradan bağımsız olarak
       kare yakalar ve BİZİM C111 pipeline'ımızı uygular.

Ayrıca PC GÖZLEMCİSİ için bir HTTP sunucusu açar:
       GET /status         → JSON (Pi link durumu, kameralar, fps, metrikler)
       GET /rpi.mjpg       → Pi'den gelen ham akış (boş ekran bile olsa)
       GET /cam<N>_raw.mjpg  → kamera N ham
       GET /cam<N>_proc.mjpg → kamera N C111 işlenmiş
Gelecekteki telemetri sistemi için forward_telemetry() kancası bırakılmıştır.

Bağımlılık: cv2 + numpy + stdlib (Python 3.6 / JetPack 4.x uyumlu).
Aynı dizindeki netframe.py, pipeline_c111.py, metrics_lite.py gerekir.

KULLANIM
--------
  python3 jetson_processor.py --rpi-port 9100 --http-port 8080 \
                              --cam0 0 --cam1 1
  # Kamera yoksa o slot 'offline' raporlanır; Pi alıcısı yine çalışır.
  # PC gözlemci:  http://<jetson-ip>:8080/status
"""

import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

import netframe as nf
from pipeline_c111 import apply_c111

PROC_SIZE = 256   # C111 işleme çözünürlüğü (main'de --proc-size ile ayarlanır)
from metrics_lite import compute_uiqm, compute_uciqe


# ── Paylaşılan durum ─────────────────────────────────────────────────────────
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.time()
        self.rpi = {"connected": False, "peer": None, "source": None,
                    "frames": 0, "fps": 0.0, "last_ts": 0.0}
        self.cams = {}   # id -> dict(opened, frames, fps, uiqm, uciqe, last_ts)
        self.jpeg = {}   # anahtar -> son JPEG bytes (mjpeg için)
        self.sample = {"available": False, "name": None, "fps": 0.0,
                       "uiqm": None, "uciqe": None}   # örnek video durumu

    def set_jpeg(self, key, buf):
        with self.lock:
            self.jpeg[key] = buf

    def get_jpeg(self, key):
        with self.lock:
            return self.jpeg.get(key)

    def snapshot(self):
        with self.lock:
            now = time.time()
            rpi = dict(self.rpi)
            # Pi 3 sn'dir kare göndermediyse "connected" düşür
            if rpi["connected"] and now - rpi["last_ts"] > 3.0:
                rpi["connected"] = False
            cams = {str(k): dict(v) for k, v in self.cams.items()}
            return {
                "uptime_s": round(now - self.started, 1),
                "rpi_link": rpi,
                "cameras": cams,
                "sample": dict(self.sample),
                "ts": now,
            }


STATE = SharedState()


# ── Telemetri kancası (gelecekteki harici sistem) ────────────────────────────
def forward_telemetry(record):
    """Gelecekteki telemetri sistemine (başka proje) aktarım noktası.
    Şimdilik no-op; ileride UDP/HTTP/seri ile doldurulacak."""
    return


# ── A) Pi-akış alıcısı ───────────────────────────────────────────────────────
def rpi_receiver(port):
    srv = nf.make_tcp_server(port)
    print("[jetson] Pi alıcısı dinliyor: 0.0.0.0:%d" % port)
    while True:
        try:
            conn, addr = srv.accept()
        except Exception:
            continue
        print("[jetson] Pi bağlandı: %s" % (addr,))
        with STATE.lock:
            STATE.rpi.update({"connected": True, "peer": "%s:%d" % addr,
                              "frames": 0, "last_ts": time.time()})
        threading.Thread(target=_handle_rpi, args=(conn, addr), daemon=True).start()


def _handle_rpi(conn, addr):
    try:
        import socket as _s
        conn.setsockopt(_s.IPPROTO_TCP, _s.TCP_NODELAY, 1)
    except OSError:
        pass
    t_win = time.time()
    f_win = 0
    try:
        while True:
            mtype, payload = nf.recv_msg(conn)
            now = time.time()
            if mtype == nf.T_FRAME:
                cam_id, ts, jpeg = nf.decode_frame_payload(payload)
                STATE.set_jpeg("rpi", jpeg)
                f_win += 1
                with STATE.lock:
                    STATE.rpi["frames"] += 1
                    STATE.rpi["last_ts"] = now
                    if now - t_win >= 1.0:
                        STATE.rpi["fps"] = round(f_win / (now - t_win), 1)
                        t_win = now; f_win = 0
                # (gelecekte: stereo veriyi burada işleyip telemetriye gönder)
            elif mtype == nf.T_HEARTBEAT:
                try:
                    hb = json.loads(payload.decode())
                    with STATE.lock:
                        STATE.rpi["source"] = hb.get("source")
                        STATE.rpi["last_ts"] = now
                except Exception:
                    pass
            elif mtype == nf.T_META:
                try:
                    meta = json.loads(payload.decode())
                    with STATE.lock:
                        STATE.rpi["source"] = meta.get("source")
                    print("[jetson] Pi el sıkışma: %s" % meta)
                except Exception:
                    pass
    except (ConnectionError, OSError):
        pass
    finally:
        conn.close()
        with STATE.lock:
            STATE.rpi["connected"] = False
        print("[jetson] Pi bağlantısı kapandı: %s" % (addr,))


def rpi_processor_worker(target_fps, metric_every):
    """Pi'den gelen akışı C111 ile İŞLER → /rpi_proc.mjpg + rpi_link metrikleri.
    Projenin asıl mimarisi: Pi kamera → Jetson C111. Her zaman en taze Pi karesini
    işler (decode → C111 → encode)."""
    interval = 1.0 / max(target_fps, 1)
    jpeg_q = [cv2.IMWRITE_JPEG_QUALITY, 80]
    n = 0
    last = None
    print("[jetson] Pi akışı C111 ile işlenecek (--process-rpi)")
    while True:
        t0 = time.time()
        buf = STATE.get_jpeg("rpi")
        if buf is None or buf is last:        # yeni kare yoksa bekle
            time.sleep(0.04)
            continue
        last = buf
        frame = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            time.sleep(0.04)
            continue
        proc = apply_c111(frame, size=PROC_SIZE)
        ok, pbuf = cv2.imencode(".jpg", proc, jpeg_q)
        if ok:
            STATE.set_jpeg("rpi_proc", pbuf.tobytes())
        n += 1
        if metric_every > 0 and n % metric_every == 0:
            try:
                u = round(compute_uiqm(proc), 3)
                q = round(compute_uciqe(proc), 3)
                with STATE.lock:
                    STATE.rpi["uiqm"] = u
                    STATE.rpi["uciqe"] = q
            except Exception:
                pass
        dt = time.time() - t0
        if dt < interval:
            time.sleep(interval - dt)


def sample_worker(path, target_fps, metric_every):
    """ÖRNEK VİDEO: dosyayı döngüde oynatır, C111 uygular →
    /sample.mjpg (ham) + /sample_proc.mjpg (iyileştirilmiş). UI'deki 'Örnek Video'
    tuşu bunu gösterir; canlı kameradan tamamen bağımsızdır."""
    import os
    name = os.path.basename(path)
    interval = 1.0 / max(target_fps, 1)
    jpeg_q = [cv2.IMWRITE_JPEG_QUALITY, 80]
    n = 0
    while True:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("[jetson] örnek video açılamadı: %s -> 5s sonra tekrar" % path)
            with STATE.lock:
                STATE.sample["available"] = False
            time.sleep(5)
            continue
        with STATE.lock:
            STATE.sample["available"] = True
            STATE.sample["name"] = name
        print("[jetson] örnek video oynatılıyor: %s" % name)
        t_win = time.time(); f_win = 0; fails = 0
        while True:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                fails += 1
                if fails > 3:
                    break                                   # bozuk → yeniden aç
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)         # sona geldi → başa sar
                continue
            fails = 0
            ok, raw_buf = cv2.imencode(".jpg", cv2.resize(frame, (640, 360)), jpeg_q)
            if ok:
                STATE.set_jpeg("sample", raw_buf.tobytes())
            proc = apply_c111(frame, size=PROC_SIZE)
            ok, p_buf = cv2.imencode(".jpg", proc, jpeg_q)
            if ok:
                STATE.set_jpeg("sample_proc", p_buf.tobytes())
            n += 1; f_win += 1
            now = time.time(); uiqm = uciqe = None
            if metric_every > 0 and n % metric_every == 0:
                try:
                    uiqm = round(compute_uiqm(proc), 3)
                    uciqe = round(compute_uciqe(proc), 3)
                except Exception:
                    pass
            with STATE.lock:
                if uiqm is not None:
                    STATE.sample["uiqm"] = uiqm; STATE.sample["uciqe"] = uciqe
                if now - t_win >= 1.0:
                    STATE.sample["fps"] = round(f_win / (now - t_win), 1)
                    t_win = now; f_win = 0
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)
        cap.release()


# ── B) Kendi kameralarıyla C111 işleme ───────────────────────────────────────
class GstCsiCamera:
    """CSI kamerayı (IMX219 vb.) gst-launch subprocess'i ile yakalar.
    OpenCV'nin GStreamer desteğine BAĞIMLI DEĞİL — ham BGR kareleri fdsink'ten
    okur. Jetson'da apt OpenCV 3.2.0 GStreamer'sız derlenmiş olsa bile çalışır.
    cv2.VideoCapture ile aynı arayüz: isOpened(), read()->(ret, frame), release()."""

    def __init__(self, sensor_id, width=1280, height=720, fps=30, flip=0,
                 out_w=640, out_h=480):
        self.out_w, self.out_h = out_w, out_h
        self.frame_bytes = out_w * out_h * 3
        # leaky kuyruk: biz yavaş işlerken eski kareleri DÜŞÜR → her zaman taze kare
        # (gecikmeyi ~2 sn'den tek-kare seviyesine indirir)
        pipe = (
            "nvarguscamerasrc sensor-id=%d ! "
            "video/x-raw(memory:NVMM),width=%d,height=%d,framerate=%d/1 ! "
            "nvvidconv flip-method=%d ! "
            "video/x-raw,width=%d,height=%d,format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
            "fdsink fd=1 sync=false"
            % (sensor_id, width, height, fps, flip, out_w, out_h)
        )
        # -q: gst-launch kendi mesajlarını basmaz → stdout = saf kare verisi
        self.proc = subprocess.Popen(
            ["gst-launch-1.0", "-q"] + pipe.split(" "),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
        )
        # İlk karenin gelmesi için kısa pay (kamera ısınması)
        self._first = self._read_exact(self.frame_bytes)

    def _read_exact(self, n):
        data = bytearray()
        while len(data) < n:
            if self.proc.poll() is not None:
                return None
            chunk = self.proc.stdout.read(n - len(data))
            if not chunk:
                return None
            data.extend(chunk)
        return bytes(data)

    def isOpened(self):
        return self._first is not None and self.proc.poll() is None

    def read(self):
        if self._first is not None:          # ilk kareyi tüket
            buf, self._first = self._first, None
        else:
            buf = self._read_exact(self.frame_bytes)
        if buf is None:
            return False, None
        frame = np.frombuffer(buf, np.uint8).reshape(self.out_h, self.out_w, 3)
        return True, frame

    def release(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=2)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _open_capture(spec, csi=False, flip=0):
    """csi=True → GstCsiCamera (sensor-id=spec). Değilse USB/V4L2 indeksi."""
    if csi:
        return GstCsiCamera(int(spec), flip=flip)
    try:
        return cv2.VideoCapture(int(spec))    # USB/V4L2
    except (ValueError, TypeError):
        return cv2.VideoCapture(spec)


def camera_worker(cam_id, spec, target_fps, metric_every, csi=False, flip=0):
    # Durumu hemen kaydet (boot'ta henüz açılmamış olabilir)
    with STATE.lock:
        STATE.cams[cam_id] = {"opened": False, "spec": str(spec), "frames": 0,
                              "fps": 0.0, "uiqm": None, "uciqe": None, "last_ts": 0.0}
    # DAYANIKLI dış döngü: kamera açılmazsa/koparsa pes etme, tekrar dene
    # (boot'ta nvargus/kamera geç hazır olabilir → "aç-gitsin" için şart)
    while True:
        cap = _open_capture(spec, csi=csi, flip=flip)
        if not (cap and cap.isOpened()):
            print("[jetson] cam%d acilamadi (spec=%s) -> 5s sonra tekrar" % (cam_id, spec))
            with STATE.lock:
                STATE.cams[cam_id]["opened"] = False
            try:
                cap.release()
            except Exception:
                pass
            time.sleep(5)
            continue

        with STATE.lock:
            STATE.cams[cam_id]["opened"] = True
        print("[jetson] cam%d acik (spec=%s) -> C111 uygulaniyor" % (cam_id, spec))
        _capture_loop(cam_id, cap, target_fps, metric_every)
        # Buraya düşerse kamera koptu → temizle, dış döngü yeniden açar
        with STATE.lock:
            STATE.cams[cam_id]["opened"] = False
        try:
            cap.release()
        except Exception:
            pass
        print("[jetson] cam%d koptu -> yeniden acilacak" % cam_id)
        time.sleep(2)


def _capture_loop(cam_id, cap, target_fps, metric_every):
    """Kameradan kare al, C111 uygula, durumu güncelle. Kare alınamazsa döner."""
    interval = 1.0 / max(target_fps, 1)
    t_win = time.time(); f_win = 0; n = 0
    fails = 0
    jpeg_q = [cv2.IMWRITE_JPEG_QUALITY, 80]
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            fails += 1
            if fails > 25:          # ~5s boyunca kare yok → kamera koptu, yeniden aç
                return
            time.sleep(0.2)
            continue
        fails = 0
        # ham
        ok, raw_buf = cv2.imencode(".jpg", frame, jpeg_q)
        if ok:
            STATE.set_jpeg("cam%d_raw" % cam_id, raw_buf.tobytes())
        # C111 işlenmiş
        proc = apply_c111(frame, size=PROC_SIZE)
        ok, proc_buf = cv2.imencode(".jpg", proc, jpeg_q)
        if ok:
            STATE.set_jpeg("cam%d_proc" % cam_id, proc_buf.tobytes())

        n += 1; f_win += 1
        uiqm = uciqe = None
        if metric_every > 0 and n % metric_every == 0:
            try:
                uiqm = round(compute_uiqm(proc), 3)
                uciqe = round(compute_uciqe(proc), 3)
            except Exception:
                pass
        now = time.time()
        with STATE.lock:
            c = STATE.cams[cam_id]
            c["frames"] += 1; c["last_ts"] = now
            if uiqm is not None:
                c["uiqm"] = uiqm; c["uciqe"] = uciqe
            if now - t_win >= 1.0:
                c["fps"] = round(f_win / (now - t_win), 1)
                t_win = now; f_win = 0

        forward_telemetry({"cam": cam_id, "uiqm": uiqm, "ts": now})
        dt = time.time() - t0
        if dt < interval:
            time.sleep(interval - dt)


# ── PC gözlemci: HTTP sunucusu ───────────────────────────────────────────────
class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass  # sessiz

    def _send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_mjpeg(self, key):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                buf = STATE.get_jpeg(key)
                if buf:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(("Content-Length: %d\r\n\r\n" % len(buf)).encode())
                    self.wfile.write(buf)
                    self.wfile.write(b"\r\n")
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/status":
            self._send_json(STATE.snapshot())
        elif path.endswith(".mjpg"):
            key = path.strip("/")[:-5]  # "/rpi.mjpg" -> "rpi"
            self._send_mjpeg(key)
        elif path == "/":
            self._send_json({"service": "jetson_processor",
                             "endpoints": ["/status", "/rpi.mjpg",
                                           "/cam0_raw.mjpg", "/cam0_proc.mjpg",
                                           "/cam1_raw.mjpg", "/cam1_proc.mjpg"]})
        else:
            self.send_response(404); self.end_headers()


def main():
    ap = argparse.ArgumentParser(description="Jetson processor + observer")
    ap.add_argument("--rpi-port", type=int, default=9100, help="Pi akış alıcı portu")
    ap.add_argument("--http-port", type=int, default=8080, help="gözlemci HTTP portu")
    ap.add_argument("--cam0", default="0", help="kamera 0 (indeks veya GStreamer)")
    ap.add_argument("--cam1", default="1", help="kamera 1 (indeks veya GStreamer)")
    ap.add_argument("--csi", action="store_true",
                    help="Jetson CSI kameraları (IMX219 vb.) — nvargus pipeline kullan")
    ap.add_argument("--flip", type=int, default=0,
                    help="CSI flip-method (0=normal, 2=180°, 6=dikey ayna)")
    ap.add_argument("--one-cam", action="store_true",
                    help="sadece cam0'ı aç (tek kamera takılıysa segfault'tan kaçın)")
    ap.add_argument("--no-cameras", action="store_true", help="kameraları açma (sadece Pi alıcısı)")
    ap.add_argument("--process-rpi", action="store_true",
                    help="Pi'den gelen akışa C111 uygula (Pi kamera → Jetson işleme)")
    ap.add_argument("--fps", type=int, default=12, help="pipeline hedef FPS")
    ap.add_argument("--proc-size", type=int, default=256,
                    help="C111 işleme çözünürlüğü (tez=256; FPS için 192/160 dene)")
    ap.add_argument("--metric-every", type=int, default=15, help="her N karede metrik (0=kapalı)")
    ap.add_argument("--sample", default=None,
                    help="örnek video dosyası (UI 'Örnek Video' tuşu için, döngüde)")
    args = ap.parse_args()

    global PROC_SIZE
    PROC_SIZE = args.proc_size

    # CSI modunda spec = sensor-id ("0"/"1"); subprocess pipeline GstCsiCamera içinde
    if args.csi:
        args.cam0, args.cam1 = "0", "1"

    # A) Pi alıcısı
    threading.Thread(target=rpi_receiver, args=(args.rpi_port,), daemon=True).start()

    # A2) Pi akışını C111 ile işle (Pi kamera → Jetson işleme mimarisi)
    if args.process_rpi:
        threading.Thread(target=rpi_processor_worker,
                         args=(args.fps, args.metric_every), daemon=True).start()

    # A3) Örnek video (UI 'Örnek Video' tuşu) — döngüde oynat + C111
    if args.sample:
        threading.Thread(target=sample_worker,
                         args=(args.sample, args.fps, args.metric_every), daemon=True).start()

    # B) Kameralar
    if not args.no_cameras:
        cam_list = [(0, args.cam0)] if args.one_cam else [(0, args.cam0), (1, args.cam1)]
        for cam_id, spec in cam_list:
            threading.Thread(
                target=camera_worker,
                args=(cam_id, spec, args.fps, args.metric_every),
                kwargs={"csi": args.csi, "flip": args.flip},
                daemon=True).start()

    # PC gözlemci HTTP
    httpd = ThreadingHTTPServer(("0.0.0.0", args.http_port), Handler)
    print("[jetson] Gözlemci HTTP: http://0.0.0.0:%d/status" % args.http_port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[jetson] Durduruldu.")


if __name__ == "__main__":
    main()
