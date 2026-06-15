"""
netframe.py — Jetson <-> Pi arası basit, güvenilir çerçeve protokolü
====================================================================
Uzunluk-önekli mesaj çerçeveleme. Sadece stdlib, Python 3.6 uyumlu.

Çerçeve düzeni:  [4B big-endian uzunluk][1B tip][yük]

Mesaj tipleri (tek byte):
    b'F'  Frame      — yük: [1B kamera_id][8B çift timestamp][JPEG bytes]
    b'H'  Heartbeat  — yük: JSON (durum/telemetri)
    b'M'  Meta       — yük: JSON (el sıkışma / kontrol)
"""

import socket
import struct

T_FRAME = b"F"
T_HEARTBEAT = b"H"
T_META = b"M"


def recv_exactly(sock, n):
    """Tam n byte oku; bağlantı kapanırsa ConnectionError."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer bağlantıyı kapattı")
        buf.extend(chunk)
    return bytes(buf)


def send_msg(sock, mtype, payload=b""):
    """Tek bir çerçeveyi atomik gönder."""
    sock.sendall(struct.pack(">I", len(payload)) + mtype + payload)


def recv_msg(sock):
    """Tek bir çerçeve oku → (mtype, payload)."""
    (length,) = struct.unpack(">I", recv_exactly(sock, 4))
    mtype = recv_exactly(sock, 1)
    payload = recv_exactly(sock, length) if length else b""
    return mtype, payload


def encode_frame_payload(camera_id, timestamp, jpeg_bytes):
    """[1B kamera_id][8B timestamp][JPEG] → bytes."""
    return struct.pack(">Bd", camera_id & 0xFF, float(timestamp)) + jpeg_bytes


def decode_frame_payload(payload):
    """bytes → (camera_id, timestamp, jpeg_bytes)."""
    camera_id, timestamp = struct.unpack(">Bd", payload[:9])
    return camera_id, timestamp, payload[9:]


def make_tcp_client(host, port, timeout=5.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((host, port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def make_tcp_server(port, backlog=4):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(backlog)
    return s
