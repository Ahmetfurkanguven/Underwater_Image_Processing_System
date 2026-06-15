from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import asyncio
import json
import os
import sys

router = APIRouter()

_API_DIR = os.path.dirname(os.path.dirname(__file__))
CONFIG_PATH = os.path.join(_API_DIR, "device_config.json")
EXAMPLE_CONFIG_PATH = os.path.join(_API_DIR, "device_config.example.json")


def load_config() -> dict:
    # device_config.json kişiseldir ve .gitignore'dadır. Yeni kurulumda yoksa
    # placeholder'lı device_config.example.json'dan kopyalanır (klonla-çalıştır
    # bozulmasın). UTF-8 zorunlu: Windows cp1254 Türkçe karakterleri bozar.
    if not os.path.exists(CONFIG_PATH) and os.path.exists(EXAMPLE_CONFIG_PATH):
        with open(EXAMPLE_CONFIG_PATH, "r", encoding="utf-8") as src:
            data = src.read()
        with open(CONFIG_PATH, "w", encoding="utf-8") as dst:
            dst.write(data)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


# ── Ping ─────────────────────────────────────────────────────────────────────

async def _ping(host: str) -> dict:
    """ICMP ping using system command. Returns {online, ping_ms}."""
    flag = "-n" if sys.platform == "win32" else "-c"
    count = "1"
    timeout_flag = ["-w", "1000"] if sys.platform == "win32" else ["-W", "1"]
    cmd = ["ping", flag, count] + timeout_flag + [host]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
        output = stdout.decode(errors="ignore")
        online = proc.returncode == 0

        ping_ms = None
        if online:
            # Parse ms from ping output (Windows: "time=12ms" or "time<1ms", Unix: "time=1.23 ms")
            import re
            m = re.search(r"time[=<]([\d.]+)\s*ms", output, re.IGNORECASE)
            if m:
                ping_ms = float(m.group(1))
            else:
                ping_ms = 0.0

        return {"online": online, "ping_ms": ping_ms}
    except Exception as e:
        return {"online": False, "ping_ms": None, "error": str(e)}


@router.get("/status")
async def get_hardware_status():
    cfg = load_config()
    results = {}
    for device, info in cfg.items():
        ping_result = await _ping(info["host"])
        results[device] = {
            "label": info["label"],
            "description": info["description"],
            "host": info["host"],
            "status": "online" if ping_result["online"] else "offline",
            "ping_ms": ping_result["ping_ms"],
            "cameras": info.get("cameras", 0),
        }
    return results


@router.get("/config")
async def get_config():
    return load_config()


# ── Jetson gözlemci proxy ─────────────────────────────────────────────────────
# PC sadece gözlemcidir: Jetson'un HTTP /status'unu çekip UI'ye iletir.
# Böylece tarayıcı doğrudan cihaz ağına bağımlı olmaz, tek origin (localhost) kalır.

def _fetch_jetson_status(cfg: dict) -> dict:
    """Jetson'un observer HTTP /status'unu çeker (bloklayan; thread'de çağrılır)."""
    import urllib.request

    jet = cfg.get("jetson", {})
    host = jet.get("host")
    obs_port = jet.get("observer_http", 8080)
    if not host:
        return {"reachable": False, "error": "Jetson host tanımlı değil"}
    url = "http://%s:%d/status" % (host, obs_port)
    try:
        with urllib.request.urlopen(url, timeout=2.5) as resp:
            data = json.loads(resp.read().decode())
        return {"reachable": True, "observer_url": "http://%s:%d" % (host, obs_port),
                "data": data}
    except Exception as e:
        return {"reachable": False,
                "observer_url": "http://%s:%d" % (host, obs_port),
                "error": str(e)}


@router.get("/pipeline-status")
async def pipeline_status():
    """
    Jetson işleyici durumunu (Pi-link feedback + kendi kamera C111 durumu)
    PC gözlemcisine iletir. Jetson'da jetson_processor.py çalışmıyorsa
    reachable=false döner.
    """
    cfg = load_config()
    result = await asyncio.to_thread(_fetch_jetson_status, cfg)
    return result


class DeviceUpdate(BaseModel):
    host: str
    port: int = 22
    username: str
    password: str = ""


@router.put("/config/{device}")
async def update_device_config(device: str, update: DeviceUpdate):
    cfg = load_config()
    if device not in cfg:
        return JSONResponse({"error": "Unknown device"}, status_code=404)
    cfg[device].update(update.model_dump())
    save_config(cfg)
    return {"status": "saved", "device": device}


# ── SSH WebSocket Proxy ───────────────────────────────────────────────────────

@router.websocket("/ws/terminal/{device}")
async def websocket_terminal(websocket: WebSocket, device: str):
    await websocket.accept()
    cfg = load_config()

    if device not in cfg:
        await websocket.send_text("\r\n\x1b[31mUnknown device.\x1b[0m\r\n")
        await websocket.close()
        return

    dev = cfg[device]
    host = dev["host"]
    port = dev.get("port", 22)
    username = dev.get("username", "")
    password = dev.get("password", "")

    # Try real SSH via asyncssh if available
    try:
        import asyncssh  # type: ignore

        await websocket.send_text(
            f"\r\n\x1b[36mConnecting to {dev['label']} ({username}@{host}:{port})...\x1b[0m\r\n"
        )

        try:
            connect_kwargs = dict(
                host=host, port=port, username=username,
                known_hosts=None, encoding=None,
            )
            if password:
                connect_kwargs["password"] = password

            async with asyncssh.connect(**connect_kwargs) as conn:
                async with conn.create_process(
                    term_type="xterm-256color", term_size=(220, 50)
                ) as proc:
                    await websocket.send_text(
                        f"\x1b[32mConnected.\x1b[0m\r\n"
                    )

                    async def read_from_ssh():
                        async for chunk in proc.stdout:
                            try:
                                await websocket.send_bytes(chunk)
                            except Exception:
                                break
                        try:
                            await websocket.close()
                        except Exception:
                            pass

                    async def read_from_ws():
                        while True:
                            try:
                                raw = await websocket.receive_text()
                            except (WebSocketDisconnect, Exception):
                                proc.stdin.write_eof()
                                break
                            try:
                                msg = json.loads(raw)
                                if msg.get("type") == "resize":
                                    proc.change_terminal_size(
                                        msg.get("cols", 80),
                                        msg.get("rows", 24),
                                    )
                            except (json.JSONDecodeError, ValueError):
                                proc.stdin.write(raw.encode())

                    await asyncio.gather(read_from_ssh(), read_from_ws())

        except asyncssh.DisconnectError as e:
            await websocket.send_text(f"\r\n\x1b[31mSSH error: {e}\x1b[0m\r\n")
        except Exception as e:
            await websocket.send_text(f"\r\n\x1b[31mConnection failed: {e}\x1b[0m\r\n")

    except ImportError:
        # asyncssh not installed — fall back to interactive mock
        await _mock_terminal(websocket, device, dev)


async def _mock_terminal(websocket: WebSocket, device: str, dev: dict):
    """Interactive mock terminal shown when asyncssh is not installed."""
    host = dev["host"]
    username = dev.get("username", "user")
    label = dev["label"]
    prompt = f"\x1b[32m{username}@{device}\x1b[0m:\x1b[34m~\x1b[0m$ "

    await websocket.send_text(
        f"\r\n\x1b[33m[MOCK] asyncssh not installed — simulated terminal for {label}\x1b[0m\r\n"
        f"\x1b[90mInstall with: pip install asyncssh\x1b[0m\r\n"
        f"\x1b[90mTarget: {username}@{host}\x1b[0m\r\n\r\n"
    )
    await websocket.send_text(prompt)

    MOCK = {
        "ls":    "Desktop  Documents  Downloads  src  camera_test  models\r\n",
        "whoami": f"{username}\r\n",
        "hostname": f"{device}\r\n",
        "pwd":   f"/home/{username}\r\n",
        "uname -a": f"Linux {device} 4.9.337-tegra #1 SMP PREEMPT Sat Apr 22 10:30:00 PDT 2023 aarch64 GNU/Linux\r\n"
                    if device == "jetson" else
                    f"Linux {device} 6.6.20+rpt-rpi-v8 #1 SMP PREEMPT Debian 1:6.6.20-1+rpt1 aarch64 GNU/Linux\r\n",
        "nvidia-smi": (
            "Sat Jun  9 12:00:00 2026\r\n"
            "+----------------------------------------------------------------------+\r\n"
            "| NVIDIA-SMI 32.6.1    Driver Version: 32.6.1   CUDA Version: 10.2   |\r\n"
            "| GPU  Name       Persistence-M| Bus-Id   Disp.A | Volatile Uncorr. ECC|\r\n"
            "| Fan  Temp  Perf  Pwr:Usage/Cap|     Memory-Usage | GPU-Util  Compute M.|\r\n"
            "|   0  NVIDIA Tegra X1  Off  | N/A  On |                  N/A          |\r\n"
            "| N/A   44C    P0    4W / 10W |    780MiB /  3956MiB |     12%     Default |\r\n"
            "+----------------------------------------------------------------------+\r\n"
        ) if device == "jetson" else "nvidia-smi: command not found\r\n",
        "vcgencmd measure_temp": "temp=52.0'C\r\n" if device == "raspberrypi" else "vcgencmd: command not found\r\n",
        "ls /dev/video*": "ls: cannot access '/dev/video*': No such file or directory\r\n"
                          if device == "raspberrypi" else "/dev/video0  /dev/video1\r\n",
        "clear": "\033[2J\033[H",
        "exit":  "\r\n\x1b[36mSession ended.\x1b[0m\r\n",
    }

    buf = ""
    try:
        while True:
            data = await websocket.receive_text()

            # Ignore JSON resize messages
            try:
                msg = json.loads(data)
                if msg.get("type") == "resize":
                    continue
            except Exception:
                pass

            for ch in data:
                if ch in ("\r", "\n"):
                    cmd = buf.strip()
                    buf = ""
                    await websocket.send_text("\r\n")
                    if cmd:
                        out = MOCK.get(cmd, f"bash: {cmd}: command not found\r\n")
                        if cmd == "exit":
                            await websocket.send_text(out)
                            await websocket.close()
                            return
                        await websocket.send_text(out)
                    await websocket.send_text(prompt)
                elif ch == "\x7f":  # backspace
                    if buf:
                        buf = buf[:-1]
                        await websocket.send_text("\b \b")
                elif ch == "\x03":  # ctrl-c
                    buf = ""
                    await websocket.send_text("^C\r\n")
                    await websocket.send_text(prompt)
                elif ord(ch) >= 32:
                    buf += ch
                    await websocket.send_text(ch)  # local echo

    except WebSocketDisconnect:
        pass
    except Exception:
        pass
