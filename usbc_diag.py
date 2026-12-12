"""
DECS USB-C diagnostic - run from the project folder:   python usbc_diag.py
Tells you exactly which stage of the wired pipeline works and how fast it is.
(Close the DECS backend first so the phone's screen recorder is free.)
"""
import os, shutil, subprocess, sys, time

NW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
HERE = os.path.dirname(os.path.abspath(__file__))


def tool(name):
    exe = name + (".exe" if os.name == "nt" else "")
    for c in (shutil.which(name), os.path.join(HERE, exe), os.path.join(HERE, "platform-tools", exe),
              os.path.join(HERE, "ffmpeg", "bin", exe)):
        if c and os.path.isfile(c):
            return c
    return None


adb, ffmpeg = tool("adb"), tool("ffmpeg")
print("adb   :", adb or "NOT FOUND")
print("ffmpeg:", ffmpeg or "NOT FOUND  (USB-C will be limited to slow screencap)")
if not adb:
    sys.exit(1)
out = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=15, creationflags=NW).stdout
print(out.strip())
ready = [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]
if not ready:
    print("No authorised device. Unlock the phone and accept 'Allow USB debugging'.")
    sys.exit(1)
serial = ready[0]

t = time.time()
subprocess.run([adb, "-s", serial, "exec-out", "screencap"], capture_output=True, timeout=15, creationflags=NW)
print(f"\nscreencap one shot: {time.time() - t:.2f}s  (=> ~{1 / max(time.time() - t, .01):.1f} fps if used as fallback)")
if not ffmpeg:
    sys.exit(0)

for size, br in ((960, 6_000_000), (720, 4_000_000), (0, 4_000_000), (1280, 8_000_000)):
    wm = subprocess.run([adb, "-s", serial, "shell", "wm", "size"], capture_output=True, text=True,
                        creationflags=NW).stdout
    cmd = [adb, "-s", serial, "exec-out", "screenrecord", "--output-format=h264", "--bit-rate", str(br),
           "--time-limit", "8"]
    if size and "x" in wm:
        w, h = map(int, wm.strip().splitlines()[-1].split(":")[1].strip().split("x"))
        k = min(1.0, size / max(w, h))
        cmd += ["--size", f"{max(144, int(w * k) // 16 * 16)}x{max(144, int(h * k) // 16 * 16)}"]
    cmd.append("-")
    ff = [ffmpeg, "-hide_banner", "-loglevel", "error", "-flags", "low_delay", "-threads", "1",
          "-probesize", "100000", "-analyzeduration", "100000", "-f", "h264", "-i", "pipe:0", "-an",
          "-q:v", "4", "-f", "mjpeg", "pipe:1"]
    a = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NW)
    f = subprocess.Popen(ff, stdin=a.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NW)
    a.stdout.close()
    t0, first, frames, buf = time.time(), None, 0, b""
    while time.time() - t0 < 9:
        c = os.read(f.stdout.fileno(), 262144)
        if not c:
            break
        buf += c
        n = buf.count(b"\xff\xd9")
        if n:
            frames += n
            buf = buf[buf.rfind(b"\xff\xd9") + 2:]
            first = first or time.time() - t0
    for p in (f, a):
        try:
            p.kill()
        except Exception:
            pass
    err = (a.stderr.read() + f.stderr.read()).decode(errors="replace").strip()[:200]
    el = max(time.time() - t0, .1)
    label = f"{size}p" if size else "native"
    print(f"profile {label:>6} @{br // 1_000_000}M : frames={frames:3d}  fps={frames / el:4.1f}  "
          f"first_frame={'%.2fs' % first if first else 'NONE'}  {('ERR: ' + err) if err else ''}")
print("\nWant: fps >= 15 and first_frame < 2s. Send me this output if it is not.")
