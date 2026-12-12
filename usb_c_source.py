"""
DECS v2 - USB-C Scrcpy Live Feed Ingestion Module (Mode 1)
===========================================================
Captures live drone/controller Android screen via scrcpy + win32gui + mss.
Integrates with HighPerformanceDetector from detection_utils.py.
"""

from __future__ import annotations

import os
import sys
import time
import shutil
import subprocess
from typing import List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import mss
except ImportError:
    mss = None

try:
    import win32gui
    import win32con
    import win32process
    HAS_WIN32 = True
except ImportError:
    win32gui = None
    win32con = None
    win32process = None
    HAS_WIN32 = False

try:
    from detection_utils import HighPerformanceDetector
except ImportError:
    try:
        from drone_ingestion.detection_utils import HighPerformanceDetector
    except ImportError:
        HighPerformanceDetector = None


def find_executable(name: str) -> Optional[str]:
    """
    Locates an executable on Windows:
    1. Checks system PATH.
    2. Searches %LOCALAPPDATA%\\Microsoft\\WinGet\\Packages.
    3. Checks common fallback directories.
    """
    target = name.lower() if name.lower().endswith(".exe") else f"{name.lower()}.exe"

    # 1. System PATH
    found = shutil.which(name) or shutil.which(target)
    if found and os.path.isfile(found):
        return found

    # 2. WinGet Packages directory
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_dir = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
        if os.path.isdir(winget_dir):
            for root, _, files in os.walk(winget_dir):
                for f in files:
                    if f.lower() == target:
                        candidate = os.path.join(root, f)
                        if os.path.isfile(candidate):
                            return candidate

    # 3. Common fallback locations on Windows
    fallback_roots = [
        r"C:\scrcpy",
        r"C:\platform-tools",
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("USERPROFILE", ""),
    ]
    for root_dir in fallback_roots:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        candidate = os.path.join(root_dir, target)
        if os.path.isfile(candidate):
            return candidate
        try:
            for item in os.listdir(root_dir):
                sub = os.path.join(root_dir, item)
                if os.path.isdir(sub):
                    sub_cand = os.path.join(sub, target)
                    if os.path.isfile(sub_cand):
                        return sub_cand
        except (PermissionError, OSError):
            continue

    return None


def list_adb_devices(adb_path: Optional[str] = None) -> List[str]:
    """Queries connected ADB devices in 'device' (authorized) state."""
    adb = adb_path or find_executable("adb")
    if not adb:
        return []

    try:
        res = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return []

        devices = []
        for line in res.stdout.strip().splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices
    except Exception:
        return []


def select_adb_device(adb_path: Optional[str] = None) -> Optional[str]:
    """Auto-selects connected ADB device if exactly 1 is attached; prompts if multiple."""
    devices = list_adb_devices(adb_path)
    if not devices:
        print("[USB-C] Warning: No active ADB devices detected via 'adb devices'.")
        return None

    if len(devices) == 1:
        print(f"[USB-C] Auto-selected single attached device: {devices[0]}")
        return devices[0]

    print(f"\n[USB-C] Detected {len(devices)} connected ADB devices:")
    for i, dev in enumerate(devices, 1):
        print(f"  [{i}] {dev}")

    try:
        choice = input(f"Select device [1-{len(devices)}] (default 1): ").strip()
        idx = int(choice) - 1 if choice else 0
        if 0 <= idx < len(devices):
            return devices[idx]
    except Exception:
        pass

    return devices[0]


class UsbCScrcpySource:
    """
    Encapsulates USB-C live feed ingestion via scrcpy + win32gui + mss.
    Provides a standardized .start(), .read(), and .stop() interface.
    """

    def __init__(
        self,
        device_serial: Optional[str] = None,
        window_title: str = "DECS_USBC_FEED",
        max_size: int = 1280,
        max_fps: int = 30,
        bit_rate: str = "8M",
        scrcpy_path: Optional[str] = None,
        adb_path: Optional[str] = None,
    ):
        self.device_serial = device_serial
        self.window_title = window_title
        self.max_size = max_size
        self.max_fps = max_fps
        self.bit_rate = str(bit_rate)

        self.scrcpy_path = scrcpy_path or find_executable("scrcpy")
        self.adb_path = adb_path or (
            os.path.join(os.path.dirname(self.scrcpy_path), "adb.exe")
            if self.scrcpy_path and os.path.isfile(os.path.join(os.path.dirname(self.scrcpy_path), "adb.exe"))
            else find_executable("adb")
        )

        self.proc: Optional[subprocess.Popen] = None
        self.hwnd: Optional[int] = None
        self.sct = None
        self.is_running = False

    def start(self) -> None:
        """Launches scrcpy subprocess, acquires window handle, and initializes MSS capture."""
        if not HAS_WIN32:
            raise RuntimeError("UsbCScrcpySource requires Windows OS with pywin32 installed.")

        if mss is None:
            raise ImportError("The 'mss' package is required. Install via 'pip install mss'.")

        if cv2 is None or np is None:
            raise ImportError("OpenCV and NumPy are required. Install via 'pip install opencv-python numpy'.")

        if not self.scrcpy_path:
            raise FileNotFoundError(
                "scrcpy.exe not found on PATH, WinGet packages, or common folders. "
                "Install via 'winget install Genymobile.scrcpy' or place in PATH."
            )

        if not self.device_serial:
            self.device_serial = select_adb_device(self.adb_path)

        cmd = [
            self.scrcpy_path,
            "--window-title", self.window_title,
            "-m", str(self.max_size),
            "--max-fps", str(self.max_fps),
            "--video-bit-rate", self.bit_rate,
            "--no-audio",
            "--stay-awake",
            "--window-x", "0",
            "--window-y", "0",
        ]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])

        print(f"[USB-C] Launching: {' '.join(cmd)}")
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        # Wait for the scrcpy SDL window to appear and have valid client dimensions
        print(f"[USB-C] Waiting for window '{self.window_title}'...")
        start_t = time.time()
        timeout = 10.0
        self.hwnd = 0

        while time.time() - start_t < timeout:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode(errors="ignore") if self.proc.stderr else ""
                raise RuntimeError(f"scrcpy exited prematurely (code {self.proc.returncode}): {err}")

            hwnd = win32gui.FindWindow(None, self.window_title)
            if hwnd and win32gui.IsWindow(hwnd):
                # Verify that this window belongs to our scrcpy process
                try:
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                    if pid == self.proc.pid or not self.proc.pid:
                        rect = win32gui.GetClientRect(hwnd)
                        if rect[2] > 0 and rect[3] > 0:
                            self.hwnd = hwnd
                            break
                except Exception:
                    pass
            time.sleep(0.1)

        if not self.hwnd:
            self.stop()
            raise TimeoutError(f"Timed out waiting for scrcpy window '{self.window_title}'.")

        # Initialize MSS instance (reuse instance for high performance)
        self.sct = mss.MSS()
        self.is_running = True
        print(f"[USB-C] Feed locked. Window handle: {self.hwnd}")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Grabs the current video frame directly from scrcpy client area via MSS.
        Returns: (ok, bgr_frame)
        """
        if not self.is_running or not self.hwnd or self.sct is None:
            return False, None

        if not win32gui.IsWindow(self.hwnd):
            return False, None

        # Restore window if minimized
        if win32gui.IsIconic(self.hwnd):
            win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)

        try:
            pt = win32gui.ClientToScreen(self.hwnd, (0, 0))
            rect = win32gui.GetClientRect(self.hwnd)
            w, h = rect[2], rect[3]

            if w <= 0 or h <= 0:
                return False, None

            monitor = {
                "top": pt[1],
                "left": pt[0],
                "width": w,
                "height": h,
            }

            sct_img = self.sct.grab(monitor)
            bgra = np.frombuffer(sct_img.raw, dtype=np.uint8).reshape((h, w, 4))
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            return True, bgr

        except Exception:
            return False, None

    def stop(self) -> None:
        """Terminates scrcpy subprocess cleanly and closes MSS session."""
        self.is_running = False

        if self.sct is not None:
            try:
                self.sct.close()
            except Exception:
                pass
            self.sct = None

        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

        self.hwnd = None
        print("[USB-C] Ingestion stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


# =====================================================================
# CLI Test Runner
# =====================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DECS v2 USB-C Feed Capture Test Runner")
    parser.add_argument("--device", "-s", default=None, help="ADB device serial")
    parser.add_argument("--max-size", "-m", type=int, default=1280, help="Max resolution limit (default: 1280)")
    parser.add_argument("--fps", type=int, default=30, help="Max FPS (default: 30)")
    parser.add_argument("--bit-rate", "-b", default="8M", help="Bitrate (default: 8M)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    args = parser.parse_args()

    print("==================================================")
    print("   DECS v2 - USB-C Tactical Feed Capture Runner   ")
    print("==================================================")

    # Initialize HighPerformanceDetector if available
    detector = None
    if HighPerformanceDetector is not None:
        try:
            print("[AI] Initializing HighPerformanceDetector...")
            detector = HighPerformanceDetector(conf_threshold=args.conf)
            print("[AI] Detector online.")
        except Exception as e:
            print(f"[AI] Notice: Detector initialization skipped ({e}). Running raw feed.")
    else:
        print("[AI] Notice: HighPerformanceDetector not found in detection_utils.py. Running raw feed.")

    DISPLAY_WINDOW = "DECS_v2_USBC"
    source = UsbCScrcpySource(
        device_serial=args.device,
        window_title="DECS_USBC_FEED",
        max_size=args.max_size,
        max_fps=args.fps,
        bit_rate=args.bit_rate,
    )

    cv2.namedWindow(DISPLAY_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    try:
        source.start()

        # Offset display window to the right so DECS_v2_USBC does not overlay DECS_USBC_FEED
        if source.hwnd and HAS_WIN32:
            try:
                rect = win32gui.GetWindowRect(source.hwnd)
                scrcpy_w = rect[2] - rect[0]
                cv2.moveWindow(DISPLAY_WINDOW, max(scrcpy_w + 20, 720), 40)
            except Exception:
                cv2.moveWindow(DISPLAY_WINDOW, 720, 40)

        print("[RUNNER] Streaming active. Press 'q' or 'Esc' to exit.")
        fps_timer = time.time()
        fps_counter = 0
        current_fps = 0.0

        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            fps_counter += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                current_fps = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer = now

            # Inference & Tactical Annotations
            if detector is not None:
                try:
                    targets = detector.detect(frame, input_size=416, active_category="ALL")
                    for t in targets:
                        x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
                        cls_name = t["class_name"]
                        conf = t["confidence"]
                        category = t.get("category", "OBJECT")

                        if category == "HUMAN":
                            color = (0, 255, 128)
                        elif category == "ANIMAL":
                            color = (255, 215, 0)
                        else:
                            color = (247, 85, 168)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{cls_name} {int(conf * 100)}%"
                        cv2.putText(
                            frame,
                            label,
                            (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                except Exception as err:
                    cv2.putText(frame, f"Detect err: {err}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Tactical HUD Header
            fh, fw = frame.shape[:2]
            cv2.putText(
                frame,
                f"DECS v2 USB-C | {fw}x{fh} | {current_fps:.1f} FPS",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (56, 189, 248),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(DISPLAY_WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q' or Esc
                break

    except KeyboardInterrupt:
        print("\n[RUNNER] Interrupted by user.")
    except Exception as e:
        print(f"[RUNNER] Error: {e}")
    finally:
        source.stop()
        cv2.destroyAllWindows()
        print("[RUNNER] Cleaned up and terminated successfully.")
