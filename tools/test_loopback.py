#!/usr/bin/env python3
"""Loopback test for the installed ClearMic Virtual Mic driver.

Plays a 1 kHz tone into the output of "ClearMic Virtual Mic", records the input of the same
device, and counts the runs of exact-zero samples inside the tone. A healthy driver has none.
A dropped sample shows as a short silent gap, which a listener hears as a crackle.

Needs ffmpeg, the installed driver, and microphone permission for the terminal.

    .venv/bin/python tools/test_loopback.py            # 5 s, exit code 1 on any gap
    .venv/bin/python tools/test_loopback.py --seconds 20 --keep out.wav
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

DEVICE = "ClearMic Virtual Mic"
SR = 48000
MIN_GAP = 8  # A 1 kHz sine never holds exact zero for 8 samples, so shorter runs are not gaps.


def output_device_index() -> int:
    """Index of the driver in ffmpeg's audiotoolbox device list."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "lavfi", "-i", "anullsrc", "-t", "0.01",
         "-f", "audiotoolbox", "-list_devices", "true", "-"],
        capture_output=True, text=True, timeout=30,
    ).stderr
    for line in out.splitlines():
        m = re.search(r"\[(\d+)\]\s+(.+?),\s", line)
        if m and m.group(2).strip() == DEVICE:
            return int(m.group(1))
    sys.exit(f"'{DEVICE}' is not an output device. Is ClearMic.driver installed?")


def find_gaps(x: np.ndarray) -> np.ndarray:
    """Lengths of exact-zero runs of at least MIN_GAP samples, inside the tone only."""
    loud = np.flatnonzero(np.abs(x) > 1e-4)
    if loud.size == 0:
        return np.array([], dtype=int)
    x = x[loud[0]:loud[-1] + 1]
    z = np.concatenate([[0], (x == 0.0).astype(np.int8), [0]])
    d = np.diff(z)
    runs = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return runs[runs >= MIN_GAP]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=5.0, help="length of the recording")
    ap.add_argument("--keep", type=Path, help="save the recording to this path")
    args = ap.parse_args()

    index = output_device_index()
    wav = args.keep or Path(tempfile.mkstemp(suffix=".wav")[1])
    record = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation",
         "-i", f":{DEVICE}", "-t", str(args.seconds), "-ac", "1", "-ar", str(SR),
         "-c:a", "pcm_f32le", str(wav)],
    )
    time.sleep(0.5)
    play = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-re", "-f", "lavfi",
         "-i", f"sine=f=1000:sample_rate={SR}:d={args.seconds + 3}", "-ac", "2",
         "-audio_device_index", str(index), "-f", "audiotoolbox", "-"],
    )
    try:
        record.wait(timeout=args.seconds + 30)
    finally:
        play.terminate()
        play.wait()
    if record.returncode != 0:
        sys.exit("Recording failed. Does the terminal have microphone permission?")

    x, _ = sf.read(str(wav), dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if not args.keep:
        wav.unlink()

    tone = x[np.abs(x) > 1e-4]
    if tone.size < SR:
        print(f"FAIL: less than 1 s of tone came back through '{DEVICE}'.")
        return 1
    gaps = find_gaps(x)
    silent_ms = gaps.sum() / SR * 1000
    print(f"{tone.size / SR:.2f} s of tone, {len(gaps)} gaps, {silent_ms:.1f} ms silent"
          + (f", gap sizes {sorted(set(gaps.tolist()))[:8]}" if len(gaps) else ""))
    if len(gaps):
        print("FAIL: the driver dropped samples.")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
