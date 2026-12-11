"""Chained Multi-Speaker Isolation + 48 kHz Speech Restoration Demo.

Pipeline:
  1. Build a realistic noisy multi-speaker mixture (Speaker A + Speaker B + real noise
     + subtle wideband AirPods-like mic coloration).
  2. Stage 1A: VoxLock (causal 24ms streaming TSE) for comparison.
  3. Stage 1B: Inworld Voice Isolator (denoising) -> MossFormer2_SS_16K (2-speaker
     separation) -> automatic target-speaker selection via enrollment correlation.
  4. Stage 2: ClearVoice MossFormer2_SR_48K -> restores 48 kHz studio bandwidth.
  5. Stage 3: Gentle 80 Hz high-pass + -1 dBFS mastering polish.
"""

import pathlib
import tempfile
import time

from clearvoice import ClearVoice
import numpy as np
from scipy import signal
import soundfile as sf
import soxr
import voxlock

from inworld import voice_isolation

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = pathlib.Path(__file__).resolve().parent / "demo_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2) + 1e-12))


def apply_wideband_mic_coloration(x_48k: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Slightly tinny wideband mic curve (not 8 kbps): 180 Hz HP + 2.2 kHz + 7.5 kHz LP."""
    sos_hp = signal.butter(2, 180.0, btype="highpass", fs=sr, output="sos")
    sos_lp = signal.butter(3, 7500.0, btype="lowpass", fs=sr, output="sos")
    y = signal.sosfilt(sos_hp, x_48k)
    y = signal.sosfilt(sos_lp, y)
    b, a = signal.iirpeak(2200.0, Q=1.4, fs=sr)
    y = 0.72 * y + 0.28 * signal.lfilter(b, a, y)
    return y.astype(np.float32)


def main() -> None:
    print("[demo] Loading clean speakers from demo/examples/sources/ ...")
    spk_a, sr_a = sf.read(ROOT / "demo/examples/sources/2035-147960-0000.flac", dtype="float32")
    spk_b, sr_b = sf.read(ROOT / "demo/examples/sources/2277-149896-0032.flac", dtype="float32")

    s14, sr14 = sf.read(ROOT / "demo/examples/sample_14.wav", dtype="float32")
    if s14.ndim == 2:
        s14 = s14.mean(axis=1)
    s14_48 = soxr.resample(s14, sr14, 48000)
    isolator = voice_isolation.VoiceIsolator("inworld/voice-isolator", mode="offline")
    s14_voice = isolator.isolate(s14_48, 48000)
    n_noise = min(len(s14_48), len(s14_voice))
    real_noise_48 = (s14_48[:n_noise] - s14_voice[:n_noise]).astype(np.float32)

    a_48 = soxr.resample(spk_a, sr_a, 48000)
    b_48 = soxr.resample(spk_b, sr_b, 48000)
    n = min(len(a_48), len(b_48), len(real_noise_48))
    a_48, b_48, noise_48 = a_48[:n], b_48[:n], real_noise_48[:n]

    a_48 = a_48 * (0.12 / rms(a_48))
    b_48 = b_48 * (0.095 / rms(b_48))
    noise_48 = noise_48 * (0.06 / rms(noise_48))

    mix_48 = np.clip(apply_wideband_mic_coloration(a_48 + b_48 + noise_48, 48000), -0.98, 0.98)

    enroll_16 = soxr.resample(a_48[: 48000 * 4], 48000, 16000).astype(np.float32)
    mix_16 = soxr.resample(mix_48, 48000, 16000).astype(np.float32)

    sf.write(OUT_DIR / "01_target_enroll.wav", enroll_16, 16000)
    sf.write(OUT_DIR / "02_noisy_multispeaker_input.wav", mix_48, 48000)

    # Stage 1A: VoxLock (causal 24ms streaming TSE)
    t0 = time.perf_counter()
    vl = voxlock.VoxLock(threads=2)
    vox_16 = vl.isolate(mix_16, sample=enroll_16)
    sf.write(OUT_DIR / "03a_voxlock_causal_16k.wav", vox_16, 16000)
    print(f"[demo] Stage 1A (VoxLock causal) in {time.perf_counter() - t0:.2f}s")

    # Stage 1B: Inworld Denoise -> MossFormer2_SS_16K Separation -> Target Match
    t1 = time.perf_counter()
    denoised_48 = isolator.isolate(mix_48, 48000)
    denoised_16 = soxr.resample(denoised_48, 48000, 16000).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, denoised_16, 16000)
        cv_ss = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])
        tracks = cv_ss(input_path=tmp.name, online_write=False)

    # Pick track that matches Speaker A's enrollment clip
    best_track = None
    best_score = -1.0
    for tr in tracks:
        arr = np.asarray(tr, dtype=np.float32).squeeze()
        m = min(len(arr), len(enroll_16))
        score = abs(float(np.corrcoef(arr[:m], enroll_16[:m])[0, 1]))
        if score > best_score:
            best_score = score
            best_track = arr
    best_track = best_track / (np.max(np.abs(best_track)) + 1e-9) * 0.85
    stage1_path = OUT_DIR / "03_stage1_isolated_speakerA_16k.wav"
    sf.write(stage1_path, best_track, 16000)
    print(f"[demo] Stage 1B (Inworld + MossFormer2_SS_16K) in {time.perf_counter() - t1:.2f}s (enroll match={best_score:.3f})")

    # Stage 2: MossFormer2_SR_48K Speech Restoration (16 kHz -> 48 kHz)
    t2 = time.perf_counter()
    cv_sr = ClearVoice(task="speech_super_resolution", model_names=["MossFormer2_SR_48K"])
    restored = cv_sr(input_path=str(stage1_path), online_write=False)
    restored_arr = np.asarray(restored, dtype=np.float32).squeeze()
    stage2_path = OUT_DIR / "04_stage2_restored_48k.wav"
    sf.write(stage2_path, restored_arr, 48000)
    print(f"[demo] Stage 2 (MossFormer2_SR_48K) in {time.perf_counter() - t2:.2f}s")

    # Stage 3: Studio Master (80 Hz HP + -1 dBFS)
    sos_master_hp = signal.butter(2, 80.0, btype="highpass", fs=48000, output="sos")
    master = signal.sosfilt(sos_master_hp, restored_arr)
    master = (master / (np.max(np.abs(master)) + 1e-9)) * 0.891
    sf.write(OUT_DIR / "05_final_studio_master_48k.wav", master.astype(np.float32), 48000)
    print("[demo] Done!")


if __name__ == "__main__":
    main()
