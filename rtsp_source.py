import os
import shutil
import subprocess
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


def resolve_ffmpeg_exe(explicit_path: Optional[str] = None) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    env_path = os.environ.get("FFMPEG_EXE")
    if env_path and os.path.isfile(env_path):
        return env_path

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    winget_root = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
    if os.path.isdir(winget_root):
        for root, _, files in os.walk(winget_root):
            if "ffmpeg.exe" in files:
                return os.path.join(root, "ffmpeg.exe")

    if os.path.isdir(r"C:\ffmpeg"):
        for root, _, files in os.walk(r"C:\ffmpeg"):
            if "ffmpeg.exe" in files:
                return os.path.join(root, "ffmpeg.exe")

    raise FileNotFoundError("ffmpeg.exe was not found on PATH, FFMPEG_EXE, WinGet packages, or C:\\ffmpeg.")


def probe_video_dimensions(
    ffprobe_exe: str,
    rtsp_url: str,
    transport: str = "tcp",
    timeout_sec: float = 8.0,
) -> Tuple[int, int]:
    cmd = [
        ffprobe_exe,
        "-v",
        "error",
        "-rtsp_transport",
        transport,
        "-analyzeduration",
        "2000000",
        "-probesize",
        "5000000",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
        rtsp_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")

    for line in proc.stdout.strip().splitlines():
        parts = line.strip().split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            w, h = int(parts[0]), int(parts[1])
            if w > 0 and h > 0:
                return w, h

    raise RuntimeError(f"Could not parse video dimensions from ffprobe output: {proc.stdout!r}")


class RtspStreamSource:
    """Low-latency wireless RTSP video source using FFmpeg raw BGR frame piping."""

    def __init__(
        self,
        rtsp_url: str = "rtsp://127.0.0.1:8554/live/drone1",
        transport: str = "tcp",
        ffmpeg_exe: Optional[str] = None,
        reconnect_delay: float = 1.0,
    ) -> None:
        self.rtsp_url = rtsp_url
        self.transport = transport
        self.ffmpeg_exe = resolve_ffmpeg_exe(ffmpeg_exe)
        self.ffprobe_exe = os.path.join(os.path.dirname(self.ffmpeg_exe), "ffprobe.exe")
        self.reconnect_delay = reconnect_delay

        self.width: Optional[int] = None
        self.height: Optional[int] = None

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._last_error: Optional[str] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None

    def start(self, wait_timeout: float = 10.0) -> "RtspStreamSource":
        if self._thread and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, name="RtspStreamSource", daemon=True)
        self._thread.start()

        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            frame, _ = self.get_latest_frame()
            if frame is not None:
                return self
            time.sleep(0.05)
        return self

    def _build_ffmpeg_cmd(self, width: int, height: int) -> list[str]:
        return [
            self.ffmpeg_exe,
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-analyzeduration",
            "2000000",
            "-probesize",
            "5000000",
            "-rtsp_transport",
            self.transport,
            "-i",
            self.rtsp_url,
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "pipe:1",
        ]

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                w, h = probe_video_dimensions(
                    self.ffprobe_exe if os.path.isfile(self.ffprobe_exe) else self.ffmpeg_exe,
                    self.rtsp_url,
                    transport=self.transport,
                )
                self.width, self.height = w, h
                frame_bytes = w * h * 3

                cmd = self._build_ffmpeg_cmd(w, h)
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=frame_bytes * 2,
                )
                self._proc = proc
                assert proc.stdout is not None

                while not self._stop_event.is_set():
                    raw = proc.stdout.read(frame_bytes)
                    if not raw or len(raw) < frame_bytes:
                        break
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
                    with self._lock:
                        self._latest_frame = arr
                        self._latest_ts = time.monotonic()
                        self._last_error = None

            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            finally:
                if self._proc is not None:
                    try:
                        self._proc.terminate()
                        self._proc.wait(timeout=1.5)
                    except Exception:
                        pass
                    self._proc = None

            if not self._stop_event.is_set():
                time.sleep(self.reconnect_delay)

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], float]:
        with self._lock:
            return self._latest_frame, self._latest_ts

    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def stop(self) -> None:
        self._stop_event.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)


if __name__ == "__main__":
    src = RtspStreamSource()
    try:
        src.start(wait_timeout=10.0)
        frame, ts = src.get_latest_frame()
        if frame is None:
            print("No frame received. Last error:", src.last_error())
        else:
            print("RtspStreamSource frame shape:", frame.shape, "dtype:", frame.dtype)
            # Quick visual check save
            cv2.imwrite("_rtsp_source_check.png", frame)
    finally:
        src.stop()
