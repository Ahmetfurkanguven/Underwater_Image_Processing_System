#!/usr/bin/env python3
"""
link_check.py — Jetson Nano <-> Raspberry Pi link doğrulama aracı
==================================================================
İki gömülü cihaz arasındaki ağ bağlantısının "kusursuz" olduğunu kanıtlar.
Rol bağımsızdır: hangi cihazın "beyin" olduğu fark etmez, her iki uçta da
aynı script çalışır (biri 'serve', diğeri 'check').

Tasarım hedefleri:
  • SIFIR harici bağımlılık — sadece Python standart kütüphanesi
  • Python 3.6 uyumlu (JetPack 4.x / Jetson Nano varsayılan Python'u)
  • Tek dosya — scp ile her iki cihaza kopyalanır

Ölçtükleri:
  1. ICMP ping        → gecikme (min/avg/max), paket kaybı
  2. TCP erişim        → port açık mı
  3. TCP RTT + jitter  → uygulama-düzeyi gidiş-dönüş gecikmesi, kararlılık
  4. Throughput        → bant genişliği (MB/s ve Mbps) — video akışı fizibilitesi
  5. Veri bütünlüğü    → gönderilen yük aynen geri geliyor mu (bozulma yok)
  6. Saat farkı (offset)→ iki cihazın saatleri ne kadar kayık (timestamp senkronu)

KULLANIM
--------
1) Bir cihazda yanıtlayıcıyı başlat (örn. Jetson):
       python3 link_check.py serve --port 9999

2) Diğer cihazda testi çalıştır (örn. Raspberry Pi):
       python3 link_check.py check --peer 192.168.1.101 --port 9999

   (PC gözlemciden de aynı 'check' çalıştırılabilir.)

Çıkış kodu: tüm kontroller PASS ise 0, aksi halde 1 (CI/otomasyon için).
"""

import argparse
import json
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import time

# ── Protokol sabitleri ──────────────────────────────────────────────────────
# Basit çerçeve: 4 byte big-endian uzunluk + 1 byte komut + yük
CMD_ECHO = b"E"      # yük aynen geri döner (RTT + bütünlük)
CMD_SINK = b"S"      # yük yutulur, sadece "OK"+alınan_byte döner (throughput)
CMD_TIME = b"T"      # sunucu kendi time.time()'ını döner (saat offseti)
MAGIC_PORT_DEFAULT = 9999

# ANSI renkler (terminal destekliyorsa)
def _c(code, s):
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return s
    return "\x1b[%sm%s\x1b[0m" % (code, s)

def green(s):  return _c("32", s)
def red(s):    return _c("31", s)
def yellow(s): return _c("33", s)
def cyan(s):   return _c("36", s)
def bold(s):   return _c("1", s)


# ── Çerçeveli soket yardımcıları ────────────────────────────────────────────
def _recv_exactly(sock, n):
    """Tam olarak n byte oku (kısmi okumalara karşı güvenli)."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Bağlantı erken kapandı")
        buf.extend(chunk)
    return bytes(buf)

def _send_frame(sock, cmd, payload=b""):
    sock.sendall(struct.pack(">I", len(payload)) + cmd + payload)

def _recv_frame(sock):
    raw_len = _recv_exactly(sock, 4)
    (length,) = struct.unpack(">I", raw_len)
    cmd = _recv_exactly(sock, 1)
    payload = _recv_exactly(sock, length) if length else b""
    return cmd, payload


# ── SERVE: yanıtlayıcı ──────────────────────────────────────────────────────
def run_server(port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(8)
    hostname = socket.gethostname()
    print(cyan("[serve] %s  link_check yanıtlayıcı  port=%d" % (hostname, port)))
    print(cyan("[serve] Bekleniyor... (Ctrl-C ile çık)"))
    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                while True:
                    cmd, payload = _recv_frame(conn)
                    if cmd == CMD_ECHO:
                        _send_frame(conn, CMD_ECHO, payload)
                    elif cmd == CMD_SINK:
                        _send_frame(conn, CMD_SINK, struct.pack(">I", len(payload)))
                    elif cmd == CMD_TIME:
                        _send_frame(conn, CMD_TIME,
                                    struct.pack(">d", time.time()))
                    else:
                        break
            except (ConnectionError, OSError):
                pass
            finally:
                conn.close()
    except KeyboardInterrupt:
        print(yellow("\n[serve] Durduruldu."))
    finally:
        srv.close()


# ── Testler ─────────────────────────────────────────────────────────────────
def test_ping(peer, count=10):
    """ICMP ping → (ok, avg_ms, loss_pct, detay)."""
    is_win = platform.system().lower().startswith("win")
    if is_win:
        cmd = ["ping", "-n", str(count), "-w", "1000", peer]
    else:
        cmd = ["ping", "-c", str(count), "-W", "1", peer]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, timeout=count + 15)
        text = out.stdout.decode(errors="ignore")
    except Exception as e:
        return False, None, 100.0, "ping çalıştırılamadı: %s" % e

    # Paket kaybı
    loss = 100.0
    m = re.search(r"([\d.]+)%\s*(packet )?loss", text, re.IGNORECASE)
    if m:
        loss = float(m.group(1))

    # Ortalama gecikme
    avg = None
    m = re.search(r"=\s*[\d.]+/([\d.]+)/", text)           # Linux: min/avg/max
    if m:
        avg = float(m.group(1))
    else:
        m = re.search(r"Average\s*=\s*([\d.]+)\s*ms", text, re.IGNORECASE)  # Win
        if m:
            avg = float(m.group(1))
        else:
            times = [float(x) for x in re.findall(r"time[=<]([\d.]+)", text)]
            if times:
                avg = sum(times) / len(times)

    ok = loss == 0.0 and avg is not None
    detail = "avg=%.2f ms, loss=%.0f%%" % (avg if avg is not None else -1, loss)
    return ok, avg, loss, detail


def _connect(peer, port, timeout=5.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((peer, port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def test_tcp_connect(peer, port):
    t0 = time.time()
    try:
        s = _connect(peer, port)
        s.close()
        return True, (time.time() - t0) * 1000.0, "port %d açık" % port
    except Exception as e:
        return False, None, "port %d kapalı/erişilemez: %s" % (port, e)


def test_rtt(peer, port, samples=50, payload_size=64):
    """Uygulama-düzeyi gidiş-dönüş gecikmesi + jitter + bütünlük."""
    payload = os.urandom(payload_size)
    rtts = []
    corrupt = 0
    try:
        s = _connect(peer, port)
    except Exception as e:
        return None, "bağlantı kurulamadı: %s" % e
    try:
        # ısınma
        _send_frame(s, CMD_ECHO, payload)
        _recv_frame(s)
        for _ in range(samples):
            t0 = time.perf_counter()
            _send_frame(s, CMD_ECHO, payload)
            _, back = _recv_frame(s)
            rtts.append((time.perf_counter() - t0) * 1000.0)
            if back != payload:
                corrupt += 1
    finally:
        s.close()
    rtts.sort()
    avg = sum(rtts) / len(rtts)
    jitter = (sum((x - avg) ** 2 for x in rtts) / len(rtts)) ** 0.5
    return {
        "min": rtts[0], "avg": avg, "max": rtts[-1],
        "p95": rtts[int(len(rtts) * 0.95) - 1], "jitter": jitter,
        "corrupt": corrupt, "samples": samples,
    }, None


def test_throughput(peer, port, total_mb=8, chunk_kb=64):
    """Tek yönlü throughput (cihaz->peer) → Mbps."""
    chunk = os.urandom(chunk_kb * 1024)
    n_chunks = int(total_mb * 1024 / chunk_kb)
    try:
        s = _connect(peer, port, timeout=20.0)
    except Exception as e:
        return None, "bağlantı kurulamadı: %s" % e
    try:
        t0 = time.perf_counter()
        sent = 0
        for _ in range(n_chunks):
            _send_frame(s, CMD_SINK, chunk)
            _, ack = _recv_frame(s)         # akış kontrolü için ack bekle
            sent += len(chunk)
        dt = time.perf_counter() - t0
    finally:
        s.close()
    mbps = (sent * 8) / dt / 1e6
    return {"mb": sent / 1e6, "secs": dt, "mbps": mbps,
            "MBps": sent / 1e6 / dt}, None


def test_clock_offset(peer, port, samples=15):
    """NTP-benzeri saat offseti tahmini (ms). + = peer ileride."""
    try:
        s = _connect(peer, port)
    except Exception as e:
        return None, "bağlantı kurulamadı: %s" % e
    offsets = []
    try:
        for _ in range(samples):
            t0 = time.time()
            _send_frame(s, CMD_TIME)
            _, payload = _recv_frame(s)
            t1 = time.time()
            (server_t,) = struct.unpack(">d", payload)
            # offset = sunucu_zamanı - istemci_orta_zamanı
            offsets.append((server_t - (t0 + t1) / 2.0) * 1000.0)
    finally:
        s.close()
    offsets.sort()
    return {"median_ms": offsets[len(offsets) // 2],
            "min_ms": offsets[0], "max_ms": offsets[-1]}, None


# ── Rapor ─────────────────────────────────────────────────────────────────
class Report:
    def __init__(self):
        self.rows = []
        self.all_pass = True

    def add(self, name, status, detail):
        # status: "PASS" | "WARN" | "FAIL"
        if status == "FAIL":
            self.all_pass = False
        self.rows.append((name, status, detail))

    def render(self):
        tag = {"PASS": green("PASS"), "WARN": yellow("WARN"), "FAIL": red("FAIL")}
        print()
        print(bold("  Sonuç          Test                     Detay"))
        print("  " + "-" * 68)
        for name, status, detail in self.rows:
            print("  [%s]  %-22s  %s" % (tag.get(status, status), name, detail))
        print("  " + "-" * 68)
        verdict = green("[OK] LINK KUSURSUZ") if self.all_pass else red("[X] SORUN VAR")
        print("  Genel: %s" % verdict)
        print()


def run_check(peer, port, throughput_mb, json_out):
    print(cyan("link_check -> hedef %s:%d  (%s)" % (peer, port, time.strftime("%H:%M:%S"))))
    rep = Report()
    raw = {}

    # 1) ICMP ping
    ok, avg, loss, detail = test_ping(peer)
    raw["ping"] = {"avg_ms": avg, "loss_pct": loss}
    if not ok:
        rep.add("ICMP ping", "FAIL", detail)
    elif avg is not None and avg < 10:
        rep.add("ICMP ping", "PASS", detail)
    else:
        rep.add("ICMP ping", "WARN", detail + " (LAN için yüksek)")

    # 2) TCP connect
    ok, ms, detail = test_tcp_connect(peer, port)
    raw["tcp_connect"] = {"ok": ok, "ms": ms}
    rep.add("TCP erişim", "PASS" if ok else "FAIL", detail)
    if not ok:
        rep.add("(yanıtlayıcı?)", "FAIL",
                "Hedefte 'serve' calisiyor mu? -> python3 link_check.py serve --port %d" % port)
        rep.render()
        if json_out:
            print(json.dumps(raw, indent=2))
        return 1

    # 3) RTT + bütünlük
    rtt, err = test_rtt(peer, port)
    raw["rtt"] = rtt or {"error": err}
    if err:
        rep.add("TCP RTT/jitter", "FAIL", err)
    else:
        d = "avg=%.2f ms, jitter=%.2f ms, p95=%.2f ms" % (rtt["avg"], rtt["jitter"], rtt["p95"])
        rep.add("TCP RTT/jitter", "PASS" if rtt["avg"] < 20 else "WARN", d)
        # bütünlük ayrı satır
        if rtt["corrupt"] == 0:
            rep.add("Veri bütünlüğü", "PASS", "%d/%d çerçeve birebir" % (rtt["samples"], rtt["samples"]))
        else:
            rep.add("Veri bütünlüğü", "FAIL", "%d bozuk çerçeve!" % rtt["corrupt"])

    # 4) Throughput
    tp, err = test_throughput(peer, port, total_mb=throughput_mb)
    raw["throughput"] = tp or {"error": err}
    if err:
        rep.add("Throughput", "FAIL", err)
    else:
        d = "%.1f Mbps (%.1f MB/s, %.1f MB / %.2fs)" % (tp["mbps"], tp["MBps"], tp["mb"], tp["secs"])
        # 1080p MJPEG akışı ~25-50 Mbps; 256x256 işlenmiş ~ birkaç Mbps
        status = "PASS" if tp["mbps"] >= 30 else ("WARN" if tp["mbps"] >= 8 else "FAIL")
        rep.add("Throughput", status, d)

    # 5) Saat offseti
    co, err = test_clock_offset(peer, port)
    raw["clock_offset"] = co or {"error": err}
    if err:
        rep.add("Saat offseti", "WARN", err)
    else:
        d = "medyan=%.1f ms (min=%.1f, max=%.1f)" % (co["median_ms"], co["min_ms"], co["max_ms"])
        status = "PASS" if abs(co["median_ms"]) < 100 else "WARN"
        rep.add("Saat offseti", status, d + ("" if status == "PASS" else " — NTP/chrony önerilir"))

    rep.render()
    if json_out:
        print(json.dumps(raw, indent=2))
    return 0 if rep.all_pass else 1


# ── CLI ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Jetson<->Pi link doğrulama")
    sub = ap.add_subparsers(dest="mode")

    ps = sub.add_parser("serve", help="yanıtlayıcıyı başlat")
    ps.add_argument("--port", type=int, default=MAGIC_PORT_DEFAULT)

    pc = sub.add_parser("check", help="peer'a karşı tam tanı çalıştır")
    pc.add_argument("--peer", required=True, help="karşı cihazın IP'si")
    pc.add_argument("--port", type=int, default=MAGIC_PORT_DEFAULT)
    pc.add_argument("--throughput-mb", type=int, default=8)
    pc.add_argument("--json", action="store_true", help="ham JSON da bas")

    args = ap.parse_args()
    if args.mode == "serve":
        run_server(args.port)
        return 0
    elif args.mode == "check":
        return run_check(args.peer, args.port, args.throughput_mb, args.json)
    else:
        ap.print_help()
        return 2


if __name__ == "__main__":
    sys.exit(main())
