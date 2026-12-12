import argparse
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from detection_utils import HighPerformanceDetector
from rtsp_source import RtspStreamSource
from source_interface import SUPPORTED_MODES, VideoFrameSource
from usb_c_source import UsbCScrcpySource


def resolve_stream_url(args: argparse.Namespace) -> str:
    return args.source_url or args.rtsp_url


def build_usbc_source(args: argparse.Namespace) -> VideoFrameSource:
    return UsbCScrcpySource(
        device_serial=args.serial,
        max_size=args.max_size,
        max_fps=args.max_fps,
    )


def build_url_stream_source(args: argparse.Namespace) -> VideoFrameSource:
    return RtspStreamSource(
        rtsp_url=resolve_stream_url(args),
        transport=args.transport,
    )


# Registry mapping mode keys to builder functions.
# Register new mode builders here without modifying the main loop.
MODE_BUILDERS: Dict[str, Callable[[argparse.Namespace], VideoFrameSource]] = {
    "usbc": build_usbc_source,
    "rtsp": build_url_stream_source,
    "skydroid": build_url_stream_source,
    "rtmp": build_url_stream_source,
    "http": build_url_stream_source,
    "custom": build_url_stream_source,
}


def register_mode_builder(
    mode: str,
    builder: Callable[[argparse.Namespace], VideoFrameSource],
) -> None:
    MODE_BUILDERS[mode] = builder


def build_source(args: argparse.Namespace) -> VideoFrameSource:
    builder = MODE_BUILDERS.get(args.mode)
    if builder is None:
        raise ValueError(f"Unsupported mode: {args.mode}")
    return builder(args)


def pull_frame(
    source: VideoFrameSource,
    last_ts: float,
    last_frame: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], float, bool]:
    if hasattr(source, "read"):
        ret, frame = source.read()
        if not ret or frame is None:
            return None, last_ts, False
        if last_frame is not None and last_frame.shape == frame.shape and np.array_equal(last_frame, frame):
            return None, last_ts, False
        return frame, time.monotonic(), True

    frame, ts = source.get_latest_frame()
    if frame is None or ts == last_ts:
        return None, ts, False
    return frame, ts, True


def maybe_resize_for_inference(frame: np.ndarray, infer_width: int) -> np.ndarray:
    if infer_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= infer_width:
        return frame
    scale = infer_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (infer_width, new_h), interpolation=cv2.INTER_LINEAR)


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    vis = frame.copy()
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        label = f"{det.get('class_name', 'OBJ')} {det.get('confidence', 0.0):.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return vis


def run_loop(args: argparse.Namespace) -> None:
    source = build_source(args)
    detector = HighPerformanceDetector(conf_threshold=args.conf)

    # Warm up detector once so first live frame is not penalized by initialization
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    _ = detector.detect(dummy)

    last_ts = 0.0
    last_frame: Optional[np.ndarray] = None
    processed = 0
    latencies_ms: list[float] = []
    start_wall = time.monotonic()

    print(f"[DECS v2] Starting mode={args.mode} (conf={args.conf}, infer_width={args.infer_width})...")
    source.start()

    try:
        while True:
            if args.max_seconds > 0 and (time.monotonic() - start_wall) >= args.max_seconds:
                break

            frame, ts, has_new = pull_frame(source, last_ts, last_frame)
            if not has_new or frame is None:
                time.sleep(0.01)
                continue

            last_ts = ts
            last_frame = frame.copy()
            infer_frame = maybe_resize_for_inference(frame, args.infer_width)

            t0 = time.perf_counter()
            detections = detector.detect(infer_frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            processed += 1
            latencies_ms.append(dt_ms)

            if processed % args.log_every == 0 or detections:
                summary = [(d.get("class_name"), round(float(d.get("confidence", 0.0)), 2)) for d in detections]
                print(f"[{args.mode.upper()}] frame#{processed} | infer={dt_ms:.1f} ms | dets={summary}")

            if not args.headless:
                display_frame = draw_detections(infer_frame, detections)
                cv2.imshow(f"DECS v2 - {args.mode.upper()}", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        source.stop()
        if not args.headless:
            cv2.destroyAllWindows()

    if latencies_ms:
        avg_ms = sum(latencies_ms) / len(latencies_ms)
        print(
            f"[DECS v2] Done: {processed} unique frames | avg infer={avg_ms:.1f} ms "
            f"(~{1000.0 / avg_ms:.1f} det/s)"
        )
    else:
        last_err = source.last_error() if hasattr(source, "last_error") else None
        print(f"[DECS v2] No unique frames processed. Last error: {last_err}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    allowed_modes = list(dict.fromkeys([*SUPPORTED_MODES.keys(), *MODE_BUILDERS.keys()]))
    p = argparse.ArgumentParser(description="DECS v2 unified detection runner")
    p.add_argument("--mode", choices=allowed_modes, required=True, help="Input source mode")
    p.add_argument("--source-url", default=None, help="Generic stream URL/URI override for URL-based modes")
    p.add_argument("--rtsp-url", default="rtsp://127.0.0.1:8554/live/drone1", help="RTSP URL for mode=rtsp")
    p.add_argument("--transport", choices=["tcp", "udp"], default="tcp", help="RTSP transport")
    p.add_argument("--serial", default=None, help="Optional ADB device serial for mode=usbc")
    p.add_argument("--max-size", type=int, default=1280, help="scrcpy max window size for mode=usbc")
    p.add_argument("--max-fps", type=int, default=30, help="scrcpy max fps for mode=usbc")
    p.add_argument("--infer-width", type=int, default=640, help="Resize frame width before inference (0=original)")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    p.add_argument("--log-every", type=int, default=15, help="Log every Nth processed frame")
    p.add_argument("--wait-timeout", type=float, default=10.0, help="Initial frame wait timeout in seconds")
    p.add_argument("--max-seconds", type=float, default=0.0, help="Stop automatically after N seconds (0=run until quit)")
    p.add_argument("--headless", action="store_true", help="Run without OpenCV display window")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_loop(parse_args())