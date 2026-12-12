"""
DECS - Multi-Input C2 Tactical Hub  (v23, rewritten ingestion core)
===================================================================
Design rules (these are what fix the stalls / ghost windows / 404 loops):

1. STRICT SOURCE RESOLUTION
   - usbc  -> ADB only. Never touches RTSP. Explicit relay URL is the only override.
   - auto  -> ready ADB device, else an *explicitly supplied* wireless URI, else a
              clear error. It never invents rtsp://127.0.0.1:8554/live/drone1.
   - rtsp/rtmp/http/skydroid/custom -> the URI the operator typed, nothing else.

2. NO EXTERNAL scrcpy WINDOW
   USB-C is read in-process:  adb exec-out screenrecord (h264) -> ffmpeg (MJPEG)
   -> reader thread. If that yields nothing it degrades to `adb exec-out screencap`.
   Child processes are killed as a *tree* on disconnect / mode switch / shutdown.

3. LATEST-FRAME-WINS, ONE PACKET PER FRAME
   capture thread -> single raw slot -> inference thread -> single packet slot ->
   every /ws/video client.  The packet = JPEG + the detections drawn on THAT frame
   + stats, so canvas, target list, counts and map markers can never disagree.

4. NOTHING BLOCKS THE EVENT LOOP
   Detection, drawing, JPEG encoding and subprocess handling live in plain threads;
   REST handlers that touch them are sync `def` (FastAPI runs them in a thread pool).
"""

import asyncio
import json
import logging
import os
import shutil
import socket
import struct
import glob
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from drone_ingestion.detection_utils import (  # noqa: E402
    HighPerformanceDetector,
    draw_and_package,
    get_local_ip,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("decs")

# One-time FFmpeg capture options for OpenCV (RTSP/RTMP/UDP/HTTP sources).
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000"
    "|analyzeduration;500000|probesize;500000|stimeout;5000000",
)

IS_WINDOWS = os.name == "nt"
VALID_CATEGORIES = {"ALL", "HUMAN", "ANIMAL", "OBJECT"}


# ----------------------------------------------------------------------------
# Location (never blocks start-up)
# ----------------------------------------------------------------------------
class LiveLocationState:
    def __init__(self):
        self.latitude = 17.0253
        self.longitude = 81.7779
        self.accuracy = 25.0
        self.from_client = False


location_state = LiveLocationState()


def _geoip_refresh():
    try:
        req = urllib.request.Request(
            "https://ipapi.co/json/", headers={"User-Agent": "DECS-Tactical-C2/1.0"}
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode())
        if not location_state.from_client:
            location_state.latitude = float(data.get("latitude", location_state.latitude))
            location_state.longitude = float(data.get("longitude", location_state.longitude))
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Notification hub (id-based so every client sees every message)
# ----------------------------------------------------------------------------
class Hub:
    def __init__(self):
        self._lock = threading.Lock()
        self._notes: List[dict] = []
        self._next_id = 1

    def push(
        self,
        message: str,
        level: str = "info",
        mode: Optional[str] = None,
        event_type: str = "notification",
        stream_stopped: bool = False,
        auto_switched: bool = False,
    ):
        now = time.time()
        with self._lock:
            if (
                self._notes
                and self._notes[-1]["message"] == message
                and now - self._notes[-1]["timestamp"] < 3.0
            ):
                return
            self._notes.append(
                {
                    "id": self._next_id,
                    "type": event_type,
                    "message": message,
                    "level": level,
                    "mode": mode,
                    "switched_to": mode if event_type == "mode_change" else None,
                    "auto_switched": auto_switched,
                    "stream_stopped": stream_stopped,
                    "timestamp": now,
                }
            )
            self._next_id += 1
            self._notes = self._notes[-60:]

    def since(self, last_id: int) -> List[dict]:
        with self._lock:
            return [n for n in self._notes if n["id"] > last_id]

    def last_id(self) -> int:
        with self._lock:
            return self._next_id - 1


hub = Hub()


# ----------------------------------------------------------------------------
# Process helpers (no console pop-ups, whole-tree kill)
# ----------------------------------------------------------------------------
def _spawn(cmd: List[str], **kw) -> subprocess.Popen:
    if IS_WINDOWS:
        kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)


def kill_tree(proc: Optional[subprocess.Popen]):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if IS_WINDOWS:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=5,
                )
            else:
                import signal

                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
        proc.wait(timeout=2)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        try:
            if stream:
                stream.close()
        except Exception:
            pass


def _find_tool(name: str, env_var: str) -> Optional[str]:
    explicit = os.environ.get(env_var)
    if explicit and os.path.isfile(explicit):
        return explicit
    found = shutil.which(name)
    if found:
        return found
    exe = name + (".exe" if IS_WINDOWS else "")
    for folder in (
        BASE_DIR,
        os.path.join(BASE_DIR, "platform-tools"),
        os.path.join(BASE_DIR, "scrcpy"),
        os.path.join(BASE_DIR, "ffmpeg", "bin"),
        os.path.join(BASE_DIR, "tools"),
    ):
        candidate = os.path.join(folder, exe)
        if os.path.isfile(candidate):
            return candidate
    return None


# ----------------------------------------------------------------------------
# ADB
# ----------------------------------------------------------------------------
def adb_list_devices() -> Tuple[Optional[str], List[Tuple[str, str]]]:
    """Return (adb_path, [(serial, state)]). state: device|unauthorized|offline|..."""
    adb = _find_tool("adb", "ADB_PATH")
    if not adb:
        return None, []
    try:
        proc = subprocess.run(
            [adb, "devices"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0,
        )
    except Exception as exc:
        log.warning("adb devices failed: %s", exc)
        return adb, []
    out: List[Tuple[str, str]] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            out.append((parts[0], parts[1]))
    return adb, out


def adb_device_size(adb: str, serial: str) -> Optional[Tuple[int, int]]:
    try:
        res = subprocess.run(
            [adb, "-s", serial, "shell", "wm", "size"],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0,
        )
        # "Physical size: 1080x2400"  (an "Override size:" line wins if present)
        size = None
        for line in res.stdout.splitlines():
            if "size:" in line:
                dims = line.split(":", 1)[1].strip()
                w, h = dims.lower().split("x")
                size = (int(w), int(h))
        return size
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Stream resolution (strict)
# ----------------------------------------------------------------------------
class StreamConfigRequest(BaseModel):
    source_type: str = "auto"
    mode: Optional[str] = None
    url: str = ""
    ip: str = ""
    port: int = 0
    path: str = ""
    serial: Optional[str] = None
    max_size: int = 1280
    max_fps: int = 30
    low_latency: bool = True
    auto_detect: bool = False


class ResolveError(Exception):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.message = message
        self.code = code


class Resolved:
    def __init__(self, mode, kind, uri="", serial=None, notice="", auto_switched=False, adb=None):
        self.mode = mode  # usbc | rtsp | rtmp | http | skydroid | custom
        self.kind = kind  # "adb" | "uri"
        self.uri = uri
        self.serial = serial
        self.notice = notice
        self.auto_switched = auto_switched
        self.adb = adb


def _pick_adb_device(cfg: StreamConfigRequest) -> Tuple[str, str]:
    adb, devices = adb_list_devices()
    if not adb:
        raise ResolveError(
            "ADB not found. Install Android platform-tools and add adb to PATH "
            "(or set ADB_PATH / drop adb.exe next to run_decs.bat).",
            409,
        )
    if not devices:
        raise ResolveError(
            "No Android device detected. Plug in the USB-C cable and enable USB debugging.", 409
        )
    wanted = (cfg.serial or "").strip()
    pool = [d for d in devices if not wanted or d[0] == wanted]
    if not pool:
        raise ResolveError(f"ADB serial '{wanted}' is not connected.", 409)
    ready = [d for d in pool if d[1] == "device"]
    if ready:
        return adb, ready[0][0]
    serial, state = pool[0]
    if state == "unauthorized":
        raise ResolveError(
            f"Device {serial} is UNAUTHORIZED - unlock the phone and tap 'Allow USB debugging'.", 409
        )
    if state == "offline":
        raise ResolveError(
            f"Device {serial} is OFFLINE - re-plug the cable or run 'adb kill-server'.", 409
        )
    raise ResolveError(f"Device {serial} is in state '{state}', not ready.", 409)


def _wireless_uri(requested: str, cfg: StreamConfigRequest) -> str:
    url = (cfg.url or "").strip()
    if requested == "skydroid":
        return url or "rtsp://192.168.144.108:554/live/ch0"
    if requested == "rtsp":
        if url:
            return url
        if cfg.ip.strip():
            path = (cfg.path or "").lstrip("/")
            return f"rtsp://{cfg.ip.strip()}:{cfg.port or 554}/{path}"
        raise ResolveError("RTSP mode needs a URL, e.g. rtsp://camera-ip:554/stream.")
    if requested == "rtmp":
        if url:
            return url
        host = cfg.ip.strip()
        path = (cfg.path or "").lstrip("/")
        if not host or not path:
            raise ResolveError("RTMP mode needs the host IP and stream path.")
        local_hosts = {"127.0.0.1", "localhost", get_local_ip()}
        # The PC *receives* the phone's RTMP push on :1935; MediaMTX republishes it
        # as RTSP on :8554, which is what OpenCV reads. This mapping happens ONLY
        # when the operator explicitly chose RTMP mode.
        if host in local_hosts:
            return f"rtsp://127.0.0.1:8554/{path}"
        return f"rtmp://{host}:{cfg.port or 1935}/{path}"
    if not url:
        raise ResolveError(f"{requested.upper()} mode needs a stream URI.")
    return url


def resolve_stream_config(cfg: StreamConfigRequest) -> Resolved:
    requested = (cfg.mode or cfg.source_type or "auto").strip().lower()
    if cfg.auto_detect and requested not in ("auto",):
        requested = "auto"

    if requested == "usbc":
        relay = (cfg.url or "").strip()
        if relay:
            return Resolved("usbc", "uri", relay, notice=f"USB-C via relay URI ({relay})")
        adb, serial = _pick_adb_device(cfg)
        return Resolved("usbc", "adb", serial=serial, adb=adb, notice=f"WIRED USB-C ({serial}) -> C2 HUD")

    if requested == "auto":
        return Resolved(
            "auto", "auto", (cfg.url or "").strip(), serial=(cfg.serial or "").strip() or None,
            auto_switched=True, notice="AUTO: scanning USB-C and wireless sources...",
        )

    if requested not in ("rtsp", "rtmp", "http", "https", "skydroid", "custom"):
        raise ResolveError(f"Unknown source type '{requested}'.")
    mode = "http" if requested == "https" else requested
    uri = _wireless_uri(mode, cfg)
    return Resolved(mode, "uri", uri, notice=f"Connecting via {mode.upper()} ({uri})")


# ----------------------------------------------------------------------------
# Capture sources
# ----------------------------------------------------------------------------
class BaseSource(threading.Thread):
    """Capture thread. Calls sink(frame) for each frame, status(text) for diagnostics."""

    stale_ok = False  # True when "no new frame" is normal (static phone screen)

    def __init__(self, sink, status, max_size, max_fps):
        super().__init__(daemon=True, name=f"decs-{type(self).__name__}")
        self.sink = sink
        self.status = status
        self.max_size = max_size
        self.max_fps = max_fps
        self.stop_event = threading.Event()
        self._procs: List[subprocess.Popen] = []
        self._plock = threading.Lock()

    def track(self, proc):
        with self._plock:
            self._procs.append(proc)
        return proc

    def stop(self):
        self.stop_event.set()
        with self._plock:
            procs, self._procs = self._procs, []
        for p in procs:
            kill_tree(p)

    def sleep(self, seconds: float) -> bool:
        """Interruptible sleep. Returns True if we should stop."""
        return self.stop_event.wait(seconds)


def probe_rtsp(url: str, timeout: float = 3.0) -> Tuple[bool, str]:
    """Cheap RTSP DESCRIBE. Tells us 404 (no publisher) without spinning up FFmpeg."""
    try:
        u = urlparse(url)
        host, port = u.hostname, u.port or 554
        if not host:
            return False, "invalid RTSP URL"
        clean = f"rtsp://{host}:{port}{u.path or '/'}"
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(
                f"DESCRIBE {clean} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n"
                f"User-Agent: DECS-probe\r\n\r\n".encode()
            )
            first = s.recv(256).split(b"\r\n", 1)[0].decode(errors="replace")
        parts = first.split()
        code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        if code in (200, 401, 403):
            return True, "ok"
        if code == 404:
            return False, f"no publisher on '{u.path}' yet (404)"
        return False, f"server answered: {first or 'nothing'}"
    except socket.timeout:
        return False, "timed out"
    except OSError as exc:
        return False, f"cannot reach server ({exc.__class__.__name__})"
    except Exception as exc:
        return False, str(exc)


class UriSource(BaseSource):
    def __init__(self, uri, *a, **kw):
        super().__init__(*a, **kw)
        self.uri = uri

    def _open(self) -> Optional[cv2.VideoCapture]:
        cap = None
        try:
            cap = cv2.VideoCapture(
                self.uri,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000],
            )
        except Exception:
            cap = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG)
        if cap is not None and cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap
        if cap is not None:
            cap.release()
        return None

    def run(self):
        backoff = 1.0
        is_rtsp = self.uri.lower().startswith("rtsp://")
        while not self.stop_event.is_set():
            if is_rtsp:
                ok, why = probe_rtsp(self.uri)
                if not ok:
                    self.status(f"Waiting for RTSP: {why}", "warning")
                    if self.sleep(backoff):
                        return
                    backoff = min(5.0, backoff * 1.6)
                    continue
            self.status(f"Opening {self.uri}", "info")
            cap = self._open()
            if cap is None:
                self.status("Source not opening - retrying", "warning")
                if self.sleep(backoff):
                    return
                backoff = min(5.0, backoff * 1.6)
                continue

            backoff = 1.0
            last_ok = time.time()
            got_first = False
            try:
                # Read as fast as frames arrive and NEVER sleep: sleeping lets the
                # FFmpeg buffer fill and adds seconds of latency. The pipeline keeps
                # only the newest frame, so over-reading costs nothing.
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        last_ok = time.time()
                        if not got_first:
                            got_first = True
                            self.status("LIVE", "success")
                        self.sink(frame)
                    elif time.time() - last_ok > 5.0:
                        self.status("Stream dropped - reconnecting", "warning")
                        break
                    else:
                        if self.sleep(0.01):
                            break
            finally:
                cap.release()
            if self.sleep(backoff):
                return


def _extract_last_jpeg(buf: bytearray) -> Optional[bytes]:
    """Pop all complete JPEGs from buf, return the newest one (latest wins)."""
    last = None
    while True:
        soi = buf.find(b"\xff\xd8")
        if soi < 0:
            buf.clear()
            break
        eoi = buf.find(b"\xff\xd9", soi + 2)
        if eoi < 0:
            if soi > 0:
                del buf[:soi]
            break
        last = bytes(buf[soi : eoi + 2])
        del buf[: eoi + 2]
    return last


class AdbSource(BaseSource):
    """USB-C capture, fully in-process (no external window).

    Tier 1  scrcpy-server  : the same low-latency server scrcpy itself uses, started
                             directly over adb with a raw h264 socket (no scrcpy window).
    Tier 2+ screenrecord   : adb exec-out screenrecord -> ffmpeg (several size/bitrate profiles).
    Last    screencap      : temporary raw-screenshot fallback, h264 retried every 30 s.
    All tiers end as: h264 -> ffmpeg -> MJPEG -> newest frame wins -> pipeline.
    """

    stale_ok = True
    # (kind, long side px (0 = device default), bit-rate)
    PROFILES = [("scrcpy", 960, 8_000_000), ("record", 960, 6_000_000),
                ("record", 720, 4_000_000), ("record", 0, 4_000_000)]

    def __init__(self, adb, serial, *a, **kw):
        super().__init__(*a, **kw)
        self.adb = adb
        self.serial = serial
        self._dev_size: Optional[Tuple[int, int]] = None
        self.profiles = list(self.PROFILES)

    def _ready(self) -> Tuple[bool, str]:
        _, devices = adb_list_devices()
        for s, state in devices:
            if s == self.serial:
                return state == "device", state
        return False, "disconnected"

    def _size_args(self, long_side: int) -> List[str]:
        if not long_side:
            return []
        if self._dev_size is None:
            self._dev_size = adb_device_size(self.adb, self.serial) or (0, 0)
        w, h = self._dev_size
        if not w or not h:
            return []
        long_side = min(long_side, self.max_size)
        scale = min(1.0, float(long_side) / max(w, h))
        w2 = max(144, int(w * scale) // 16 * 16)  # many HW encoders need multiples of 16
        h2 = max(144, int(h * scale) // 16 * 16)
        return ["--size", f"{w2}x{h2}"]

    def _ffmpeg_cmd(self, ffmpeg: str) -> List[str]:
        return [ffmpeg, "-hide_banner", "-loglevel", "error",
                "-flags", "low_delay",  # NOTE: no "-fflags nobuffer": it starves raw h264 pipes
                "-threads", "1",        # frame-threaded decode adds N frames of latency
                "-probesize", "100000", "-analyzeduration", "100000",
                "-f", "h264", "-i", "pipe:0", "-an", "-threads", "1",
                "-q:v", "4", "-flush_packets", "1", "-f", "mjpeg", "pipe:1"]

    @staticmethod
    def _drain(stream, tag, tails):
        try:
            for line in iter(stream.readline, b""):
                txt = line.decode(errors="replace").strip()
                if txt:
                    tails.append(f"{tag}: {txt}")
                    del tails[:-4]
        except Exception:
            pass

    # ---- tier 1: scrcpy-server over adb, no window --------------------------
    def _scrcpy_files(self) -> Tuple[Optional[str], Optional[str]]:
        scrcpy = _find_tool("scrcpy", "SCRCPY_PATH")
        server = os.environ.get("SCRCPY_SERVER_PATH")
        if not server:
            dirs = ([os.path.dirname(scrcpy)] if scrcpy else []) + [
                BASE_DIR, os.path.join(BASE_DIR, "scrcpy"), os.path.join(BASE_DIR, "tools")]
            for d in dirs:
                hits = [f for f in glob.glob(os.path.join(d, "scrcpy-server*")) if os.path.isfile(f)]
                if hits:
                    server = hits[0]
                    break
        version = os.environ.get("SCRCPY_VERSION")
        if not version and scrcpy:
            try:
                out = subprocess.run([scrcpy, "--version"], capture_output=True, text=True, timeout=8,
                                     creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0).stdout
                m = re.search(r"scrcpy\s+v?(\d+(?:\.\d+)+)", out)
                version = m.group(1) if m else None
            except Exception:
                pass
        return server, version

    def _start_scrcpy(self, ffmpeg, long_side, bitrate, tails):
        """Returns (ffmpeg_proc, cleanup_fn). Raises RuntimeError('NOFILES: ...') if unusable."""
        server, ver = self._scrcpy_files()
        if not server or not ver:
            raise RuntimeError("NOFILES: scrcpy-server/version not found (install scrcpy, or set "
                               "SCRCPY_SERVER_PATH and SCRCPY_VERSION)")
        if int(ver.split(".")[0]) < 2:
            raise RuntimeError(f"NOFILES: scrcpy {ver} is too old (need 2.x or newer)")
        nw = subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0
        r = subprocess.run([self.adb, "-s", self.serial, "push", server, "/data/local/tmp/scrcpy-server.jar"],
                           capture_output=True, text=True, timeout=20, creationflags=nw)
        if r.returncode != 0:
            raise RuntimeError(f"adb push failed: {(r.stderr or r.stdout).strip()[:120]}")
        scid = f"{random.getrandbits(31):08x}"
        with socket.socket() as tmp:
            tmp.bind(("127.0.0.1", 0))
            port = tmp.getsockname()[1]
        subprocess.run([self.adb, "-s", self.serial, "forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"],
                       capture_output=True, timeout=10, creationflags=nw)
        srv_cmd = [self.adb, "-s", self.serial, "shell",
                   "CLASSPATH=/data/local/tmp/scrcpy-server.jar", "app_process", "/",
                   "com.genymobile.scrcpy.Server", ver, f"scid={scid}", "log_level=warn",
                   "audio=false", "control=false", "video_codec=h264",
                   f"max_size={long_side or 1280}", f"video_bit_rate={bitrate}",
                   f"max_fps={max(15, min(self.max_fps, 60))}",
                   "tunnel_forward=true", "raw_video_stream=true", "cleanup=false"]
        srv = self.track(_spawn(srv_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT))
        threading.Thread(target=self._drain, args=(srv.stdout, "scrcpy", tails), daemon=True).start()

        sock = None
        first = b""
        deadline = time.time() + 9
        while time.time() < deadline and not self.stop_event.is_set():
            try:
                c = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                c.settimeout(2.0)
                first = c.recv(65536)
                if first:
                    c.settimeout(None)
                    sock = c
                    break
                c.close()
            except (OSError, socket.timeout):
                pass
            if srv.poll() is not None:
                break
            time.sleep(0.25)

        def cleanup():
            try:
                if sock:
                    sock.close()
            except Exception:
                pass
            kill_tree(srv)
            try:
                subprocess.run([self.adb, "-s", self.serial, "forward", "--remove", f"tcp:{port}"],
                               capture_output=True, timeout=5, creationflags=nw)
            except Exception:
                pass

        if not sock:
            cleanup()
            raise RuntimeError("scrcpy server gave no video: " + (" | ".join(tails) or "no output"))

        ff_p = self.track(_spawn(self._ffmpeg_cmd(ffmpeg), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, bufsize=0))

        def pump():
            try:
                ff_p.stdin.write(first)
                while not self.stop_event.is_set():
                    d = sock.recv(65536)
                    if not d:
                        break
                    ff_p.stdin.write(d)
            except Exception:
                pass
            finally:
                try:
                    ff_p.stdin.close()
                except Exception:
                    pass

        threading.Thread(target=pump, daemon=True, name="decs-scrcpy-pump").start()
        return ff_p, cleanup

    # ---- tier 2: screenrecord ------------------------------------------------
    def _start_record(self, ffmpeg, long_side, bitrate, tails):
        adb_cmd = [self.adb, "-s", self.serial, "exec-out", "screenrecord",
                   "--output-format=h264", "--bit-rate", str(bitrate), "--time-limit", "170"]
        adb_cmd += self._size_args(long_side) + ["-"]
        adb_p = self.track(_spawn(adb_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0))
        ff_p = self.track(_spawn(self._ffmpeg_cmd(ffmpeg), stdin=adb_p.stdout, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, bufsize=0))
        adb_p.stdout.close()
        threading.Thread(target=self._drain, args=(adb_p.stderr, "adb", tails), daemon=True).start()
        return ff_p, lambda: kill_tree(adb_p)

    # ---- shared consumer: ffmpeg MJPEG out -> newest frame -> sink -------------
    def _consume(self, ff_p, label, tails) -> int:
        st = {"frames": 0}
        threading.Thread(target=self._drain, args=(ff_p.stderr, "ffmpeg", tails), daemon=True).start()
        started = time.time()

        def watchdog():
            while not self.stop_event.is_set() and ff_p.poll() is None:
                if st["frames"] == 0 and time.time() - started > 8.0:
                    kill_tree(ff_p)
                    return
                time.sleep(0.25)

        threading.Thread(target=watchdog, daemon=True).start()

        # Reader drains the pipe continuously and keeps only the NEWEST JPEG so decode /
        # YOLO load can never back-pressure the phone (that turns into seconds of lag).
        latest = {"jpg": None, "n": 0, "eof": False}
        cond = threading.Condition()
        fd = ff_p.stdout.fileno()

        def reader():
            buf = bytearray()
            try:
                while not self.stop_event.is_set():
                    chunk = os.read(fd, 262144)
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > 8_000_000:
                        buf.clear()
                    jpg = _extract_last_jpeg(buf)
                    if jpg is not None:
                        with cond:
                            latest["jpg"] = jpg
                            latest["n"] += 1
                            cond.notify_all()
            except Exception:
                pass
            finally:
                with cond:
                    latest["eof"] = True
                    cond.notify_all()

        threading.Thread(target=reader, daemon=True, name="decs-adb-reader").start()

        interval = 1.0 / max(5, min(self.max_fps, 60))
        last_emit = 0.0
        last_n = 0
        while not self.stop_event.is_set():
            with cond:
                while latest["n"] == last_n and not latest["eof"] and not self.stop_event.is_set():
                    cond.wait(timeout=0.25)
                if latest["n"] == last_n:
                    if latest["eof"]:
                        break
                    continue
            wait = interval - (time.time() - last_emit)
            if wait > 0 and self.sleep(wait):
                break
            with cond:
                jpg, last_n = latest["jpg"], latest["n"]  # newest wins
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            last_emit = time.time()
            st["frames"] += 1
            if st["frames"] == 1:
                self.status(f"LIVE {label}", "success")
            self.sink(frame)
        return st["frames"]

    def _run_stream(self, ffmpeg: str, prof) -> Tuple[int, str]:
        kind, long_side, bitrate = prof
        tails: List[str] = []
        cleanup = lambda: None  # noqa: E731
        ff_p = None
        frames = 0
        try:
            if kind == "scrcpy":
                ff_p, cleanup = self._start_scrcpy(ffmpeg, long_side, bitrate, tails)
                label = f"scrcpy {long_side}p"
            else:
                ff_p, cleanup = self._start_record(ffmpeg, long_side, bitrate, tails)
                label = f"h264 {long_side}p" if long_side else "h264 native"
            frames = self._consume(ff_p, label, tails)
        except Exception as exc:
            tails.append(str(exc))
        finally:
            kill_tree(ff_p)
            cleanup()
        return frames, " | ".join(tails) or "no data"

    # ---- raw screencap fallback (no PNG compression) -------------------------
    def _screencap_once(self) -> Optional[np.ndarray]:
        proc = None
        try:
            proc = self.track(_spawn([self.adb, "-s", self.serial, "exec-out", "screencap"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
            deadline = time.time() + 8
            while True:
                try:
                    out, _ = proc.communicate(timeout=0.3)
                    break
                except subprocess.TimeoutExpired:
                    if self.stop_event.is_set() or time.time() > deadline:
                        return None
            if not out or len(out) < 16:
                return None
            w, h, _fmt = struct.unpack("<III", out[:12])
            px = w * h * 4
            hdr = len(out) - px
            if w and h and hdr in (12, 16):
                rgba = np.frombuffer(out, np.uint8, count=px, offset=hdr).reshape(h, w, 4)
                return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
        finally:
            kill_tree(proc)

    def _run_screencap(self, until: float) -> int:
        frames = fails = 0
        while not self.stop_event.is_set() and time.time() < until and fails < 4:
            frame = self._screencap_once()
            if frame is None:
                fails += 1
                if self.sleep(0.3):
                    break
                continue
            fails = 0
            h, w = frame.shape[:2]
            if max(h, w) > self.max_size:
                sc = self.max_size / float(max(h, w))
                frame = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            frames += 1
            if frames == 1:
                self.status("LIVE screencap (slow fallback)", "success")
            self.sink(frame)
        return frames

    def run(self):
        ffmpeg = _find_tool("ffmpeg", "FFMPEG_PATH")
        if not ffmpeg:
            hub.push("ffmpeg not found - USB-C limited to slow screencap. Put ffmpeg.exe on PATH "
                     "or next to run_decs.bat for smooth video.", "warning", "usbc")
        idx = 0
        screencap_until = 0.0 if ffmpeg else float("inf")
        backoff = 1.0
        while not self.stop_event.is_set():
            ok, state = self._ready()
            if not ok:
                msg = {
                    "unauthorized": "Phone UNAUTHORIZED - tap 'Allow USB debugging' on the device",
                    "offline": "Phone OFFLINE - re-plug the USB-C cable",
                }.get(state, f"USB device {self.serial} disconnected - waiting for re-plug")
                self.status(msg, "warning")
                if self.sleep(backoff):
                    return
                backoff = min(4.0, backoff * 1.5)
                continue
            backoff = 1.0

            if time.time() >= screencap_until:
                prof = self.profiles[idx]
                self.status(f"Starting USB-C capture ({prof[0]} {prof[1] or 'native'}, "
                            f"{idx + 1}/{len(self.profiles)})", "info")
                got, diag = self._run_stream(ffmpeg, prof)
                if self.stop_event.is_set():
                    return
                if got == 0:
                    hub.push(f"USB-C {prof[0]} profile {idx + 1} gave no frames ({diag[:150]})",
                             "warning", "usbc")
                    if "NOFILES" in diag:
                        self.profiles = [p for p in self.profiles if p[0] != prof[0]]  # never retry
                        idx = 0
                    else:
                        idx += 1
                    if idx >= len(self.profiles):
                        idx = 0
                        screencap_until = time.time() + 30
                        hub.push("All h264 profiles failed - raw screencap for 30 s, then retrying",
                                 "warning", "usbc")
                # got > 0: this profile works - keep it and restart (e.g. screenrecord time-limit)
            else:
                self._run_screencap(screencap_until)
            if self.sleep(0.2):
                return


def mediamtx_ready_paths() -> Optional[List[str]]:
    """Ask MediaMTX's control API which paths have a live publisher.
    Returns None when the API is off (enable with `api: yes` in mediamtx.yml)."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:9997/v3/paths/list", timeout=0.6) as r:
            data = json.loads(r.read().decode())
        return [i["name"] for i in data.get("items", []) if i.get("ready")]
    except Exception:
        return None


def discover_wireless(extra_url: str = "") -> Optional[str]:
    """First wireless source that is genuinely live right now, else None."""
    cands: List[str] = []
    if extra_url:
        if not extra_url.lower().startswith("rtsp://"):
            return extra_url  # explicit non-RTSP URI: trust it
        cands.append(extra_url)
    names = mediamtx_ready_paths()
    if names is not None:
        cands += [f"rtsp://127.0.0.1:8554/{n}" for n in names]
    else:
        cands.append("rtsp://127.0.0.1:8554/live/drone1")
    cands.append("rtsp://192.168.144.108:554/live/ch0")  # Skydroid H12/H16 default
    seen = set()
    for u in cands:
        if u in seen:
            continue
        seen.add(u)
        ok, _ = probe_rtsp(u, timeout=0.8)
        if ok:
            return u
    return None


class AutoSource(BaseSource):
    """Supervisor: watches wired + wireless, connects to whatever is live, prefers
    USB-C, falls back / re-acquires automatically when a link appears or drops."""

    def __init__(self, extra_url, serial, *a, **kw):
        super().__init__(*a, **kw)
        self.extra_url = extra_url
        self.serial = serial
        self.child: Optional[BaseSource] = None
        self.child_kind: Optional[str] = None
        self.child_label = ""
        self._child_started = 0.0
        self._last_frame = 0.0

    @property
    def stale_ok(self):  # type: ignore[override]
        return bool(self.child and self.child.stale_ok)

    def _mark(self, frame):
        self._last_frame = time.time()
        self.sink(frame)

    def _child_status(self, text, level="info"):
        if text.startswith("LIVE"):
            self.status(f"LIVE via {self.child_label}", "success")
        else:
            self.status(f"AUTO [{self.child_label}] {text}", level)

    def _drop_child(self):
        if self.child:
            self.child.stop()
            self.child.join(timeout=3.0)
        self.child = self.child_kind = None

    def _wired(self) -> Optional[Tuple[str, str]]:
        adb, devices = adb_list_devices()
        if not adb:
            return None
        for s, state in devices:
            if state == "device" and (not self.serial or s == self.serial):
                return adb, s
        return None

    def stop(self):
        super().stop()
        if self.child:
            self.child.stop()

    def _start_child(self, kind, label, factory):
        self.child_kind, self.child_label = kind, label
        self._child_started = time.time()
        self._last_frame = 0.0
        self.child = factory()
        self.child.start()
        hub.push(f"AUTO: connecting {label}", "info", "auto")

    def run(self):
        scans = 0
        while not self.stop_event.is_set():
            scans += 1
            wired = self._wired()
            if self.child:
                since = self._last_frame or self._child_started
                silent = (not self.child.stale_ok) and time.time() - since > 8.0
                if wired and self.child_kind != "usbc":
                    hub.push("AUTO: USB-C available - switching to wired", "success", "auto")
                    self._drop_child()
                elif not wired and self.child_kind == "usbc":
                    hub.push("AUTO: USB-C lost - scanning for wireless", "warning", "auto")
                    self._drop_child()
                elif silent or not self.child.is_alive():
                    hub.push(f"AUTO: {self.child_label} went quiet - rescanning", "warning", "auto")
                    self._drop_child()
            if not self.child:
                if wired:
                    adb, serial = wired
                    self._start_child("usbc", f"USB-C {serial}", lambda: AdbSource(
                        adb, serial, self._mark, self._child_status, self.max_size, self.max_fps))
                else:
                    uri = discover_wireless(self.extra_url)
                    if uri:
                        self._start_child("wireless", uri, lambda: UriSource(
                            uri, self._mark, self._child_status, self.max_size, self.max_fps))
                    else:
                        self.status("AUTO: scanning - plug in USB-C or start the wireless stream", "info")
            if self.sleep(2.0 if self.child else 2.5):
                break
        self._drop_child()


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def _waiting_frame(text: str, sub: str = "", tick: int = 0) -> np.ndarray:
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (14, 19, 30)
    cv2.rectangle(frame, (24, 24), (830, 456), (30, 58, 95), 2)
    x = 40 + ((tick * 14) % 770)
    cv2.line(frame, (x, 30), (x, 450), (35, 95, 145), 1)
    cv2.putText(frame, "DECS TACTICAL C2 - NO LIVE VIDEO", (48, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2, cv2.LINE_AA)
    cv2.putText(frame, text[:70], (48, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (203, 213, 225), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(frame, sub[:90], (48, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
    return frame


class Rate:
    """Tiny sliding-window events/sec."""

    def __init__(self, span=2.0):
        self.span = span
        self.t: List[float] = []

    def tick(self):
        now = time.time()
        self.t.append(now)
        cut = now - self.span
        while self.t and self.t[0] < cut:
            self.t.pop(0)

    def value(self) -> float:
        now = time.time()
        pts = [x for x in self.t if x > now - self.span]
        return round(len(pts) / self.span, 1)


class Session:
    _ids = 0

    def __init__(self, resolved: Resolved, cfg: StreamConfigRequest):
        Session._ids += 1
        self.id = Session._ids
        self.resolved = resolved
        self.cfg = cfg
        self.stop_event = threading.Event()
        self.source: Optional[BaseSource] = None
        self.infer: Optional[threading.Thread] = None
        self.detect_thread: Optional[threading.Thread] = None
        self.det_lock = threading.Lock()
        self.det_targets: list = []
        self.det_w = self.det_h = 0
        self.det_time = 0.0
        self.det_count = 0
        self.det_size = 640
        self.status_text = "Initializing"
        self.status_level = "info"
        self.captured = 0
        self.processed = 0
        self.last_raw_time = 0.0
        self.cap_rate = Rate()
        self.ai_rate = Rate()
        self.infer_ms = 0.0
        self.state = "connecting"  # connecting | live | no_signal | stopped


class Pipeline:
    def __init__(self):
        self.ctl = threading.RLock()  # serialises start/stop
        self.session: Optional[Session] = None

        # raw slot
        self.raw_cond = threading.Condition()
        self.raw_frame: Optional[np.ndarray] = None
        self.raw_seq = 0

        # packet slot (seq is monotonic for the whole process: never reset)
        self.pkt_lock = threading.Lock()
        self.packet: Optional[bytes] = None
        self.packet_seq = 0
        self.last_targets: list = []
        self.last_stats: dict = {"state": "idle"}

        self.detector: Optional[HighPerformanceDetector] = None
        self.detector_error: Optional[str] = None
        self.active_category = "ALL"
        self.active_orientation = 0

        self.rec_lock = threading.Lock()
        self.recording = False
        self.rec_paused = False
        self.rec_path: Optional[str] = None
        self._rec_close_req = False

    # ---- detector ---------------------------------------------------------
    def load_detector(self):
        try:
            self.detector = HighPerformanceDetector(conf_threshold=0.25)
            hub.push("AI engine ready", "success")
        except Exception as exc:  # keep video alive even if YOLO is broken
            self.detector_error = str(exc)
            log.exception("detector load failed")
            hub.push(f"AI engine failed to load: {exc}", "warning")

    # ---- control ----------------------------------------------------------
    @property
    def is_running(self) -> bool:
        s = self.session
        return bool(s and not s.stop_event.is_set())

    def set_orientation(self, deg: int):
        self.active_orientation = int(round(deg / 90.0)) * 90 % 360

    def set_filter(self, cat: str):
        cat = (cat or "ALL").strip().upper()
        self.active_category = cat if cat in VALID_CATEGORIES else "ALL"

    def start(self, resolved: Resolved, cfg: StreamConfigRequest) -> Session:
        with self.ctl:
            self._stop_locked()
            sess = Session(resolved, cfg)
            self.session = sess
            with self.raw_cond:
                self.raw_frame = None
                self.raw_seq += 1  # wake nothing stale; frames from old sessions are rejected by id
            self._publish_status_frame(sess, "Connecting...", resolved.notice)

            def sink(frame, s=sess):
                if s.stop_event.is_set() or self.session is not s:
                    return
                s.captured += 1
                s.last_raw_time = time.time()
                s.cap_rate.tick()
                with self.raw_cond:
                    self.raw_frame = frame
                    self.raw_seq += 1
                    self.raw_cond.notify_all()

            def status(text, level="info", s=sess):
                if s.stop_event.is_set():
                    return
                s.status_text, s.status_level = text, level
                if text == "LIVE" or text.startswith("LIVE"):
                    s.state = "live"
                    hub.push(f"Live {resolved.mode.upper()} feed streaming into HUD", "success",
                             resolved.mode)
                else:
                    hub.push(text, level, resolved.mode)

            if resolved.kind == "auto":
                src = AutoSource(resolved.uri, resolved.serial, sink, status, cfg.max_size, cfg.max_fps)
            elif resolved.kind == "adb":
                src = AdbSource(resolved.adb, resolved.serial, sink, status, cfg.max_size, cfg.max_fps)
            else:
                src = UriSource(resolved.uri, sink, status, cfg.max_size, cfg.max_fps)
            sess.source = src
            sess.infer = threading.Thread(target=self._render_loop, args=(sess,), daemon=True,
                                          name="decs-render")
            sess.detect_thread = threading.Thread(target=self._detect_loop, args=(sess,), daemon=True,
                                                  name="decs-detect")
            sess.infer.start()
            sess.detect_thread.start()
            src.start()
            return sess

    def _stop_locked(self):
        sess = self.session
        if not sess:
            return
        sess.stop_event.set()
        sess.state = "stopped"
        if sess.source:
            sess.source.stop()  # kills adb/ffmpeg trees
        with self.raw_cond:
            self.raw_cond.notify_all()
        for th in (sess.source, sess.infer, sess.detect_thread):
            if th and th.is_alive() and th is not threading.current_thread():
                th.join(timeout=3.0)
        self.session = None
        with self.raw_cond:
            self.raw_frame = None
        self.stop_recording()
        with self.pkt_lock:
            self.packet = None
            self.last_targets = []
            self.last_stats = {"state": "idle"}

    def stop(self, notify: bool = False):
        with self.ctl:
            prev = self.session.resolved.mode if self.session else None
            self._stop_locked()
        if notify and prev:
            hub.push(f"Disconnected from {prev.upper()}", "info", prev,
                     event_type="mode_change", stream_stopped=True)

    # ---- recording --------------------------------------------------------
    def start_recording(self, save_dir: Optional[str]):
        if not self.is_running:
            return False, "No active stream to record."
        if not save_dir or not os.path.isdir(save_dir):
            save_dir = os.path.join(BASE_DIR, "recordings")
        os.makedirs(save_dir, exist_ok=True)
        with self.rec_lock:
            self.rec_path = os.path.join(save_dir, f"DECS_RECORDING_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
            self.recording, self.rec_paused, self._rec_close_req = True, False, False
            return True, self.rec_path

    def pause_recording(self):
        with self.rec_lock:
            if self.recording:
                self.rec_paused = True
                return True, self.rec_path
        return False, "Not recording"

    def resume_recording(self):
        with self.rec_lock:
            if self.recording:
                self.rec_paused = False
                return True, self.rec_path
        return False, "Not recording"

    def stop_recording(self):
        with self.rec_lock:
            path = self.rec_path
            self.recording = self.rec_paused = False
            self._rec_close_req = True  # inference thread owns/releases the writer
            self.rec_path = None
            return path

    # ---- packets ----------------------------------------------------------
    def _publish(self, sess: Session, jpeg: bytes, targets: list, w: int, h: int, state: str,
                 pip: bytes = b""):
        stats = {
            "state": state,
            "status": sess.status_text,
            "mode": sess.resolved.mode,
            "session": sess.id,
            "captured": sess.captured,
            "processed": sess.processed,
            "cap_fps": sess.cap_rate.value(),
            "ai_fps": sess.ai_rate.value(),
            "infer_ms": round(sess.infer_ms),
            "det_size": sess.det_size,
            "age_ms": round((time.time() - sess.last_raw_time) * 1000) if sess.last_raw_time else None,
            "detections": len(targets),
            "ai": "ready" if self.detector else ("error" if self.detector_error else "loading"),
            "orientation": self.active_orientation,
            "category": self.active_category,
            "width": w,
            "height": h,
        }
        with self.pkt_lock:
            if self.session is not sess:
                return
            self.packet_seq += 1
            header = json.dumps({"seq": self.packet_seq, "targets": targets, "stats": stats, "pip": len(pip)},
                                separators=(",", ":")).encode()
            self.packet = struct.pack(">I", len(header)) + header + jpeg + pip
            self.last_targets = targets
            self.last_stats = stats

    def _publish_status_frame(self, sess: Session, text: str, sub: str = "", tick: int = 0):
        frame = _waiting_frame(text, sub, tick)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            self._publish(sess, buf.tobytes(), [], frame.shape[1], frame.shape[0], sess.state)

    def snapshot(self) -> Tuple[Optional[bytes], int]:
        with self.pkt_lock:
            return self.packet, self.packet_seq

    def diagnostics(self) -> dict:
        with self.pkt_lock:
            stats = dict(self.last_stats)
        s = self.session
        return {
            "running": self.is_running,
            "mode": s.resolved.mode if s else None,
            "uri": (s.resolved.uri or f"adb:{s.resolved.serial}") if s else None,
            "stats": stats,
            "recording": self.recording,
            "source_alive": bool(s and s.source and s.source.is_alive()),
        }

    # ---- inference --------------------------------------------------------
    # Two threads per session so video latency never depends on YOLO speed:
    #   detect : newest frame -> downscale -> YOLO -> latest boxes (normalised to its input)
    #   render : every new frame -> enhance -> draw the latest boxes -> JPEG -> packet
    # Boxes lag the picture by at most one inference (~0.1-0.3 s); the picture itself
    # runs at capture rate. Each packet still carries exactly the boxes drawn on it.
    DET_MAX_DIM = 960      # detector input long side (accuracy)
    DISPLAY_MAX_DIM = 1280  # what the operator sees

    @staticmethod
    def _enhance(frame: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(frame, (0, 0), 1.1)
        return cv2.addWeighted(frame, 1.45, blur, -0.45, 0)  # unsharp mask

    @staticmethod
    def _prep_for_detection(frame: np.ndarray) -> np.ndarray:
        if float(frame[::8, ::8].mean()) < 85.0:  # dark scene -> lift local contrast
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
            return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        return frame

    def _detect_loop(self, sess: Session):
        last_seq = -1
        last_err = 0.0
        ema = 0.0
        while not sess.stop_event.is_set():
            frame = None
            with self.raw_cond:
                if self.raw_seq == last_seq or self.raw_frame is None:
                    self.raw_cond.wait(timeout=0.25)
                if self.raw_frame is not None and self.raw_seq != last_seq and not sess.stop_event.is_set():
                    frame = self.raw_frame
                    last_seq = self.raw_seq
            det = self.detector
            if frame is None or det is None:
                continue
            t0 = time.time()
            try:
                h0, w0 = frame.shape[:2]
                if max(h0, w0) > self.DET_MAX_DIM:
                    sc = self.DET_MAX_DIM / float(max(h0, w0))
                    small = cv2.resize(frame, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
                else:
                    small = frame
                small = self._prep_for_detection(small)
                targets = list(det.detect(small, input_size=sess.det_size,
                                          active_category=self.active_category,
                                          orientation_deg=self.active_orientation) or [])
                with sess.det_lock:
                    sess.det_targets = targets
                    sess.det_h, sess.det_w = small.shape[:2]
                    sess.det_time = time.time()
                    sess.det_count += 1
            except Exception:
                if t0 - last_err > 5:
                    last_err = t0
                    log.exception("detect() failed")
                continue
            ms = (time.time() - t0) * 1000.0
            sess.infer_ms = ms
            sess.ai_rate.tick()
            ema = ms if ema == 0 else ema * 0.8 + ms * 0.2
            # adapt input size to the CPU: keep detections fresh (<~350 ms)
            if ema > 450 and sess.det_size > 512:
                sess.det_size -= 64
                ema = 0
            elif ema and ema < 160 and sess.det_size < 640:
                sess.det_size += 64
                ema = 0

    def _render_loop(self, sess: Session):
        encode = [int(cv2.IMWRITE_JPEG_QUALITY), 88]
        last_seq = -1
        tick = 0
        last_err = 0.0
        writer = None
        writer_path = None
        last_status_pub = 0.0
        min_interval = 1.0 / max(10, min(int(sess.cfg.max_fps or 30), 60))
        last_pub = 0.0
        max_dim = max(640, min(int(sess.cfg.max_size or 1280), self.DISPLAY_MAX_DIM))

        def close_writer():
            nonlocal writer, writer_path
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            writer = writer_path = None

        try:
            while not sess.stop_event.is_set():
                frame = None
                with self.raw_cond:
                    if self.raw_seq == last_seq or self.raw_frame is None:
                        self.raw_cond.wait(timeout=0.25)
                    if self.raw_frame is not None and self.raw_seq != last_seq and not sess.stop_event.is_set():
                        frame = self.raw_frame
                        last_seq = self.raw_seq

                now = time.time()
                if frame is None:
                    never_live = sess.last_raw_time == 0.0
                    lost = (not never_live) and (now - sess.last_raw_time > 2.5) and not (
                        sess.source and sess.source.stale_ok)
                    if (never_live or lost) and now - last_status_pub > 0.6:
                        last_status_pub = now
                        tick += 1
                        sess.state = "no_signal" if lost else "connecting"
                        self._publish_status_frame(
                            sess, sess.status_text,
                            "Signal lost - retrying" if lost else sess.resolved.notice, tick)
                    if self._rec_close_req:
                        close_writer()
                    continue

                if now - last_pub < min_interval:
                    continue  # latest wins: skip, the next frame is newer anyway
                last_pub = now
                if sess.state != "live":
                    sess.state = "live"

                t0 = time.time()
                frame = frame.copy()
                h0, w0 = frame.shape[:2]
                if max(h0, w0) > max_dim:
                    sc = max_dim / float(max(h0, w0))
                    frame = cv2.resize(frame, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
                frame = self._enhance(frame)
                fh, fw = frame.shape[:2]
                pip_bytes = b""
                if sess.source is not None and sess.source.stale_ok:  # wired USB-C only
                    tw = 320
                    thumb = cv2.resize(frame, (tw, max(2, int(fh * tw / float(fw)))), interpolation=cv2.INTER_AREA)
                    okp, pbuf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                    if okp:
                        pip_bytes = pbuf.tobytes()

                with sess.det_lock:
                    raw_t, dw, dh, dt = sess.det_targets, sess.det_w, sess.det_h, sess.det_time
                targets: list = []
                ttl = 3.0 if (sess.source and sess.source.stale_ok) else 1.2
                if raw_t and dw and dh and (now - dt) < ttl:
                    sx, sy = fw / float(dw), fh / float(dh)
                    for t in raw_t:
                        c = dict(t)
                        c["x1"], c["x2"] = int(t["x1"] * sx), int(t["x2"] * sx)
                        c["y1"], c["y2"] = int(t["y1"] * sy), int(t["y2"] * sy)
                        targets.append(c)
                try:
                    payload = draw_and_package(frame, targets, drone_telemetry={
                        "lat": location_state.latitude, "lon": location_state.longitude})
                    for i, t in enumerate(payload):
                        targets[i] = {**targets[i], **t}
                except Exception:
                    if now - last_err > 5:
                        last_err = now
                        log.exception("draw_and_package() failed")
                    targets = [t for t in targets if "latitude" in t]

                with self.rec_lock:
                    want, paused, path, close_req = (self.recording, self.rec_paused,
                                                     self.rec_path, self._rec_close_req)
                if close_req and not want:
                    close_writer()
                elif want and not paused and path:
                    if writer is None or writer_path != path:
                        close_writer()
                        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (fw, fh))
                        writer_path = path
                    if writer is not None and writer.isOpened():
                        writer.write(frame)

                ok, buf = cv2.imencode(".jpg", frame, encode)
                if not ok:
                    continue
                sess.processed += 1
                self._publish(sess, buf.tobytes(), targets, fw, fh, "live", pip_bytes)
        except Exception:
            log.exception("render loop crashed")
        finally:
            close_writer()


pipeline = Pipeline()


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_geoip_refresh, daemon=True).start()
    threading.Thread(target=pipeline.load_detector, daemon=True, name="decs-model").start()
    yield
    pipeline.stop()


app = FastAPI(title="DECS Universal Tactical C2 Hub", version="23.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


class OrientationRequest(BaseModel):
    orientation: int


class FilterConfigRequest(BaseModel):
    category: str


class RecordStartRequest(BaseModel):
    save_dir: Optional[str] = None


class ClientLocationReport(BaseModel):
    latitude: float
    longitude: float
    accuracy: float


@app.post("/api/stream/connect")
def connect_stream(cfg: StreamConfigRequest):
    try:
        resolved = resolve_stream_config(cfg)
    except ResolveError as err:
        pipeline.stop()  # a failed connect must leave nothing running
        hub.push(err.message, "warning", cfg.mode or cfg.source_type)
        raise HTTPException(status_code=err.code, detail=err.message)
    sess = pipeline.start(resolved, cfg)
    hub.push(resolved.notice, "success", resolved.mode, event_type="mode_change",
             auto_switched=resolved.auto_switched)
    return {
        "status": "CONNECTED",
        "mode": resolved.mode,
        "source_type": resolved.mode,
        "url": resolved.uri or (f"adb:{resolved.serial}" if resolved.serial else "auto"),
        "serial": resolved.serial,
        "auto_switched": resolved.auto_switched,
        "message": resolved.notice,
        "session": sess.id,
    }


@app.post("/api/stream/disconnect")
def disconnect_stream():
    pipeline.stop(notify=True)
    return {"status": "DISCONNECTED"}


@app.get("/api/stream/devices")
def list_devices():
    adb, devices = adb_list_devices()
    return {"adb": adb, "ffmpeg": _find_tool("ffmpeg", "FFMPEG_PATH"),
            "devices": [{"serial": s, "state": st} for s, st in devices]}


@app.get("/api/stream/status")
def stream_status():
    return pipeline.diagnostics()


@app.post("/api/stream/orientation")
async def update_orientation(req: OrientationRequest):
    pipeline.set_orientation(req.orientation)
    return {"status": "SUCCESS", "orientation": pipeline.active_orientation}


@app.post("/api/stream/filter")
async def update_filter(req: FilterConfigRequest):
    pipeline.set_filter(req.category)
    return {"status": "SUCCESS", "active_category": pipeline.active_category}


@app.post("/api/target/set")
async def set_target_lock(file: UploadFile = File(...)):
    contents = await file.read()
    det = pipeline.detector
    if det is None:
        return {"status": "ERROR", "message": "AI engine is still loading - try again in a moment."}
    ok, label = await asyncio.to_thread(det.set_target_lock, contents, file.filename or "Target")
    return {"status": "TARGET_LOCKED", "label": label} if ok else {"status": "ERROR", "message": label}


@app.post("/api/target/clear")
async def clear_target_lock():
    if pipeline.detector is not None:
        pipeline.detector.clear_target_lock()
    return {"status": "TARGET_CLEARED"}


@app.post("/api/record/start")
async def start_recording(req: RecordStartRequest):
    ok, msg = pipeline.start_recording(req.save_dir)
    return {"status": "RECORDING", "filepath": msg} if ok else {"status": "ERROR", "message": msg}


@app.post("/api/record/pause")
async def pause_recording():
    ok, msg = pipeline.pause_recording()
    return {"status": "PAUSED", "filepath": msg} if ok else {"status": "ERROR", "message": msg}


@app.post("/api/record/resume")
async def resume_recording():
    ok, msg = pipeline.resume_recording()
    return {"status": "RECORDING", "filepath": msg} if ok else {"status": "ERROR", "message": msg}


@app.post("/api/record/stop")
async def stop_recording():
    return {"status": "STOPPED", "filepath": pipeline.stop_recording() or "None"}


@app.post("/api/system/location")
async def update_location(report: ClientLocationReport):
    location_state.latitude, location_state.longitude = report.latitude, report.longitude
    location_state.accuracy, location_state.from_client = report.accuracy, True
    return {"status": "SUCCESS", "lat": report.latitude, "lon": report.longitude}


@app.get("/api/system/info")
async def system_info():
    s = pipeline.session
    return {
        "ip": get_local_ip(),
        "latitude": location_state.latitude,
        "longitude": location_state.longitude,
        "active_stream": (s.resolved.uri or f"adb:{s.resolved.serial}") if s else None,
        "active_mode": s.resolved.mode if s else None,
        "active_source_type": s.resolved.mode if s else None,
        "is_streaming": pipeline.is_running,
        "active_category": pipeline.active_category,
        "ai": "ready" if pipeline.detector else ("error" if pipeline.detector_error else "loading"),
    }


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    """Notifications + health stats only. Detections travel inside the video packet."""
    await ws.accept()
    last_id = max(0, hub.last_id() - 3)
    try:
        while True:
            for note in hub.since(last_id):
                last_id = note["id"]
                await ws.send_text(json.dumps(note))
            await ws.send_text(json.dumps({"type": "stats", "stats": pipeline.diagnostics()["stats"],
                                           "running": pipeline.is_running}))
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception:
        log.exception("telemetry socket error")


@app.websocket("/ws/video")
async def ws_video(ws: WebSocket):
    """Binary message = [u32 BE header_len][header JSON][JPEG]. Latest packet wins."""
    await ws.accept()
    last_seq = -1
    try:
        while True:
            pkt, seq = pipeline.snapshot()
            if pkt is not None and seq != last_seq:
                last_seq = seq
                await ws.send_bytes(pkt)  # a slow client only ever skips to the newest
            await asyncio.sleep(0.01)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception:
        log.exception("video socket error")


frontend_path = os.path.join(BASE_DIR, "frontend")
if os.path.isdir(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

    @app.get("/")
    async def serve_index():
        index_file = os.path.join(frontend_path, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file, headers={"Cache-Control": "no-store"})
        return {"message": "Frontend not found"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
