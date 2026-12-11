"""FastAPI inference backend for Voice Isolator Studio."""

from collections import OrderedDict
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
import numpy as np
import soundfile as sf
import soxr
import torch
import voxlock

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEMO_DIR = pathlib.Path(__file__).resolve().parent / "demo"
ENGINE_DIR = ROOT / "engine"
for _dir in (DEMO_DIR, ENGINE_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import example_audio
import live
from inworld import voice_isolation

SAMPLE_RATE = 48000
MAX_OFFLINE_SECONDS = 600
MAX_CLIPS = 30


def _device_info(device: torch.device) -> tuple[str, str]:
    if device.type == "mps":
        return "Metal GPU (MPS)", "metal"
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        return f"CUDA GPU ({name})", "gpu"
    return "CPU", "cpu"


def _wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _decode_audio_bytes(data: bytes, filename: str) -> tuple[np.ndarray, int]:
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        return np.asarray(audio, dtype=np.float32), int(sr)
    except Exception:
        # Fallback to ffmpeg for browser-recorded webm/ogg/m4a/aac
        suffix = pathlib.Path(filename or "audio.bin").suffix or ".bin"
        with tempfile.NamedTemporaryFile(suffix=suffix) as src, tempfile.NamedTemporaryFile(
            suffix=".wav"
        ) as dst:
            src.write(data)
            src.flush()
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    src.name,
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-f",
                    "wav",
                    dst.name,
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                raise HTTPException(
                    status_code=400,
                    detail="Could not decode audio file. Please upload WAV, MP3, FLAC, OGG, or M4A.",
                )
            audio, sr = sf.read(dst.name, dtype="float32", always_2d=False)
            return np.asarray(audio, dtype=np.float32), int(sr)


class StudioState:
    def __init__(self) -> None:
        self.device = voice_isolation.isolator.default_device()
        self.device_label, self.device_kind = _device_info(self.device)
        shared_lock = threading.RLock()
        self.offline_lock = shared_lock
        self.realtime_lock = shared_lock if self.device.type == "mps" else threading.RLock()

        self.offline = voice_isolation.VoiceIsolator(
            "inworld/voice-isolator",
            mode="offline",
            device=self.device,
        )
        self.realtime = voice_isolation.VoiceIsolator(
            "voice-isolator-v1-realtime",
            mode="streaming",
            lookahead_frames=live.LOOKAHEAD_FRAMES,
            device=self.device,
        )
        self.voxlock = voxlock.VoxLock(threads=2)
        self.voxlock_lock = threading.RLock()
        self.enrolled_voice: np.ndarray | None = None
        self.enrolled_seconds: float = 0.0

        # Warm up Metal/CUDA kernels with 0.5s of silence
        silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        with self.offline_lock:
            self.offline.isolate(silence, SAMPLE_RATE)
        with self.realtime_lock:
            stream = self.realtime.stream(block_frames=live.BLOCK_FRAMES)
            stream.push(silence)
            stream.flush(as_numpy=True)
        with self.voxlock_lock:
            vs = self.voxlock.live()
            vs.push(np.zeros(8000, dtype=np.float32))
            vs.flush()

        self.examples: dict[str, pathlib.Path] = {}
        self.example_list: list[dict] = []
        if example_audio.DEFAULT_DIRECTORY.is_dir():
            loaded = example_audio.load_examples(example_audio.DEFAULT_DIRECTORY)
            for row, label in zip(loaded.rows, loaded.labels):
                p = pathlib.Path(row[0])
                info = sf.info(p)
                self.examples[label] = p
                self.example_list.append(
                    {
                        "id": label,
                        "filename": p.name,
                        "label": label.replace("_", " ").title(),
                        "duration": round(info.duration, 2),
                        "url": f"/api/examples/{p.name}",
                    }
                )

        self.clips: OrderedDict[str, dict[str, bytes]] = OrderedDict()
        self.clips_lock = threading.Lock()

    def store_clip(
        self,
        raw: np.ndarray,
        voice: np.ndarray,
        background: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> str:
        clip_id = uuid.uuid4().hex[:12]
        payload = {
            "input": _wav_bytes(raw, sample_rate),
            "voice": _wav_bytes(voice, sample_rate),
            "background": _wav_bytes(background, sample_rate),
        }
        with self.clips_lock:
            self.clips[clip_id] = payload
            while len(self.clips) > MAX_CLIPS:
                self.clips.popitem(last=False)
        return clip_id


state: StudioState | None = None


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    global state
    print(f"[backend] Loading Inworld Voice Isolator models...", flush=True)
    state = StudioState()
    print(f"[backend] Ready on {state.device_label} ({len(state.example_list)} examples)", flush=True)
    yield
    state = None


app = FastAPI(title="Inworld Voice Isolator Studio Backend", lifespan=lifespan)


@app.get("/health")
def health():
    if state is None:
        return {"ready": False}
    return {
        "ready": True,
        "device": state.device_label,
        "device_kind": state.device_kind,
        "offline_model": "voice-isolator-v1",
        "realtime_model": "voice-isolator-v1-realtime",
        "lookahead_ms": 20,
        "voxlock_ready": True,
        "enrolled": state.enrolled_voice is not None,
        "enrolled_seconds": round(state.enrolled_seconds, 2),
    }


@app.post("/enroll")
async def enroll_voice(file: UploadFile = File(...)):
    assert state is not None
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    audio, sr = _decode_audio_bytes(raw_bytes, file.filename or "enroll.wav")
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if sr != 16000:
        audio = soxr.resample(audio, sr, 16000)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
    if audio.size < 16000 * 3:
        raise HTTPException(status_code=400, detail="Enrollment clip must be at least 3 seconds long.")
    # Cap enrollment sample at 10 seconds
    audio = audio[: 16000 * 10]
    state.enrolled_voice = audio
    state.enrolled_seconds = audio.size / 16000.0
    return {"enrolled": True, "enrolled_seconds": round(state.enrolled_seconds, 2)}


@app.delete("/enroll")
def clear_enrollment():
    assert state is not None
    state.enrolled_voice = None
    state.enrolled_seconds = 0.0
    return {"enrolled": False, "enrolled_seconds": 0.0}


@app.get("/examples")
def list_examples():
    assert state is not None
    return state.example_list


def _range_response(data: bytes, media_type: str, request: Request, headers: dict[str, str] | None = None) -> Response:
    total = len(data)
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=3600",
        **(headers or {}),
    }
    range_header = request.headers.get("range")
    if not range_header or not range_header.startswith("bytes="):
        base_headers["Content-Length"] = str(total)
        return Response(content=data, status_code=200, media_type=media_type, headers=base_headers)

    spec = range_header[6:].split(",", 1)[0].strip()
    start_s, _, end_s = spec.partition("-")
    try:
        if start_s == "":
            suffix = int(end_s)
            start = max(0, total - suffix)
            end = total - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else total - 1
    except ValueError:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})

    if start < 0 or start >= total or end < start:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
    end = min(end, total - 1)
    chunk = data[start : end + 1]
    base_headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    base_headers["Content-Length"] = str(len(chunk))
    return Response(content=chunk, status_code=206, media_type=media_type, headers=base_headers)


@app.get("/examples/{filename}")
def get_example(filename: str, request: Request):
    assert state is not None
    for p in state.examples.values():
        if p.name == filename:
            return _range_response(p.read_bytes(), "audio/wav", request)
    raise HTTPException(status_code=404, detail="Example not found")


@app.get("/audio/{clip_id}/{kind}.wav")
def get_clip_audio(clip_id: str, kind: str, request: Request):
    assert state is not None
    if kind not in ("input", "voice", "background"):
        raise HTTPException(status_code=404, detail="Invalid audio kind")
    with state.clips_lock:
        clip = state.clips.get(clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip expired or not found")
    return _range_response(
        clip[kind],
        "audio/wav",
        request,
        headers={"Content-Disposition": f'inline; filename="{clip_id}-{kind}.wav"'},
    )


@app.post("/isolate")
async def isolate_offline(
    file: UploadFile | None = File(default=None),
    sample: str | None = Form(default=None),
):
    assert state is not None
    if sample:
        path = state.examples.get(sample)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample: {sample}")
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        source_name = path.name
    elif file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        audio, sr = _decode_audio_bytes(raw_bytes, file.filename or "upload.wav")
        source_name = file.filename or "recording.wav"
    else:
        raise HTTPException(status_code=400, detail="Provide an audio file or sample")

    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE)
        audio = np.ascontiguousarray(audio, dtype=np.float32)

    max_samples = MAX_OFFLINE_SECONDS * SAMPLE_RATE
    if audio.size > max_samples:
        audio = audio[:max_samples]
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="Audio has zero samples")

    duration = audio.size / SAMPLE_RATE

    def _run():
        t0 = time.perf_counter()
        with state.offline_lock:
            voice = state.offline.isolate(audio, SAMPLE_RATE)
        elapsed = time.perf_counter() - t0
        return np.asarray(voice, dtype=np.float32), elapsed

    import asyncio

    voice, elapsed = await asyncio.to_thread(_run)
    n = min(audio.size, voice.size)
    aligned_in = audio[:n]
    aligned_voice = voice[:n]
    background = aligned_in - aligned_voice

    clip_id = state.store_clip(aligned_in, aligned_voice, background)
    rtf = elapsed / max(duration, 1e-6)

    return {
        "clip_id": clip_id,
        "source_name": source_name,
        "duration": round(duration, 2),
        "elapsed": round(elapsed, 3),
        "rtf": round(rtf, 3),
        "speedup": round(1.0 / max(rtf, 1e-6), 1),
        "device": state.device_label,
        "input_url": f"/api/audio/{clip_id}/input.wav",
        "voice_url": f"/api/audio/{clip_id}/voice.wav",
        "background_url": f"/api/audio/{clip_id}/background.wav",
        "plots": {
            "input": live._plot(aligned_in[: SAMPLE_RATE * 10]),
            "voice": live._plot(aligned_voice[: SAMPLE_RATE * 10]),
            "background": live._plot(background[: SAMPLE_RATE * 10]),
        },
    }


class VoxLockSession:
    """Target-speaker live session using VoxLock (16 kHz mono)."""

    SR = 16000

    def __init__(
        self,
        vl: voxlock.VoxLock,
        enrolled: np.ndarray | None,
        max_seconds: float = 60.0,
        window_seconds: float = 6.0,
        model_lock=None,
    ) -> None:
        self._vl = vl
        self._lock = threading.RLock()
        self._model_lock = model_lock or threading.RLock()
        with self._model_lock:
            self._stream = vl.stream(enrolled) if enrolled is not None else vl.live()
        self._max_seconds = float(max_seconds)
        self._capacity = max(1, int(self._max_seconds * self.SR))
        self._window = max(1, int(window_seconds * self.SR))
        self._input = np.empty(self._capacity, dtype=np.float32)
        self._output = np.empty(self._capacity, dtype=np.float32)
        self._input_count = 0
        self._output_count = 0
        self._source_rate: int | None = None
        self._source_count = 0
        self._resampler = None
        self._processing_seconds = 0.0
        self._finished = False
        self._limit_reached = False

    @property
    def finished(self) -> bool:
        return self._finished

    def _feed(self, samples: np.ndarray) -> None:
        samples = samples[: self._capacity - self._input_count]
        if samples.size == 0:
            return
        end = self._input_count + samples.size
        self._input[self._input_count : end] = samples
        self._input_count = end
        with self._model_lock:
            t0 = time.perf_counter()
            out = self._stream.push(samples)
            self._processing_seconds += time.perf_counter() - t0
        if out is not None and len(out) > 0:
            out_arr = np.asarray(out, dtype=np.float32)
            cnt = min(out_arr.size, self._capacity - self._output_count)
            self._output[self._output_count : self._output_count + cnt] = out_arr[:cnt]
            self._output_count += cnt

    def push(self, audio: tuple[int, np.ndarray]) -> live.LiveUpdate:
        with self._lock:
            if self._finished:
                return self.snapshot()
            rate, raw = audio
            samples = live._mono_float(np.asarray(raw))
            if samples.size == 0:
                return self.snapshot()
            if self._source_rate is None:
                if rate != self.SR:
                    self._resampler = soxr.ResampleStream(rate, self.SR, 1, dtype="float32")
                self._source_rate = int(rate)
            self._source_count += samples.size
            converted = samples if self._resampler is None else self._resampler.resample_chunk(samples)
            self._feed(converted)
            if self._source_count >= int(self._max_seconds * rate):
                self._limit_reached = True
                self._finish()
            return self.snapshot()

    def _finish(self) -> None:
        if self._finished:
            return
        if self._resampler is not None:
            self._feed(self._resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True))
            self._resampler = None
        if self._input_count:
            with self._model_lock:
                t0 = time.perf_counter()
                out = self._stream.flush()
                self._processing_seconds += time.perf_counter() - t0
            if out is not None and len(out) > 0:
                out_arr = np.asarray(out, dtype=np.float32)
                cnt = min(out_arr.size, self._capacity - self._output_count)
                self._output[self._output_count : self._output_count + cnt] = out_arr[:cnt]
                self._output_count += cnt
        self._stream = None
        self._finished = True

    def finish(self) -> tuple[int, np.ndarray]:
        with self._lock:
            self._finish()
            return self.SR, self._output[: self._output_count].copy()

    def recorded(self) -> tuple[int, np.ndarray]:
        with self._lock:
            return self.SR, self._input[: self._input_count].copy()

    def snapshot(self) -> live.LiveUpdate:
        with self._lock:
            end = self._output_count
            start = max(0, end - self._window)
            vis = {
                "sample_rate": self.SR,
                "start_seconds": start / self.SR,
                "end_seconds": end / self.SR,
                "frequency_hz": [0, self.SR // 2],
                "decibels": [live.MIN_DECIBELS, 0],
                "input": live._plot(self._input[start:end]),
                "output": live._plot(self._output[start:end]),
            }
            return live.LiveUpdate(
                input_seconds=(self._source_count / self._source_rate if self._source_rate else 0.0),
                output_seconds=end / self.SR,
                processing_seconds=self._processing_seconds,
                finished=self._finished,
                limit_reached=self._limit_reached,
                visualization=vis,
            )

    def reset(self) -> None:
        with self._lock:
            self._stream = None
            self._resampler = None
            self._input = np.empty(0, dtype=np.float32)
            self._output = np.empty(0, dtype=np.float32)
            self._input_count = self._output_count = self._source_count = 0
            self._finished = True


def _finalize_live(session: live.LiveSession | VoxLockSession, engine: str) -> dict:
    assert state is not None
    sr, voice = session.finish()
    _, raw = session.recorded()
    n = min(raw.size, voice.size)
    raw = raw[:n]
    voice = voice[:n]
    background = raw - voice
    proc_sec = session._processing_seconds
    limit_reached = session._limit_reached
    clip_id = state.store_clip(raw, voice, background, sample_rate=sr)
    duration = n / sr if sr else 0.0
    rtf = proc_sec / max(duration, 1e-6)
    device_label = "CPU (ONNX INT8)" if engine == "voxlock" else state.device_label
    return {
        "type": "finished",
        "engine": engine,
        "clip_id": clip_id,
        "duration": round(duration, 2),
        "processing_seconds": round(proc_sec, 3),
        "rtf": round(rtf, 3),
        "speedup": round(1.0 / max(rtf, 1e-6), 1) if rtf > 0 else 0.0,
        "limit_reached": limit_reached,
        "device": device_label,
        "input_url": f"/api/audio/{clip_id}/input.wav",
        "voice_url": f"/api/audio/{clip_id}/voice.wav",
        "background_url": f"/api/audio/{clip_id}/background.wav",
    }


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    assert state is not None
    await websocket.accept()
    session: live.LiveSession | VoxLockSession | None = None
    sample_rate = SAMPLE_RATE
    engine = "inworld"

    import asyncio

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "start":
                    if session is not None:
                        session.reset()
                    sample_rate = int(data.get("sample_rate", SAMPLE_RATE))
                    max_seconds = float(data.get("max_seconds", 60.0))
                    engine = data.get("engine", "inworld")
                    if engine == "voxlock":
                        session = VoxLockSession(
                            state.voxlock,
                            state.enrolled_voice,
                            max_seconds=min(max(max_seconds, 5.0), 60.0),
                            window_seconds=6.0,
                            model_lock=state.voxlock_lock,
                        )
                    else:
                        engine = "inworld"
                        session = live.LiveSession(
                            state.realtime,
                            max_seconds=min(max(max_seconds, 5.0), 60.0),
                            window_seconds=6.0,
                            model_lock=state.realtime_lock,
                        )
                    await websocket.send_json(
                        {
                            "type": "started",
                            "engine": engine,
                            "device": "CPU (ONNX INT8)" if engine == "voxlock" else state.device_label,
                            "sample_rate": sample_rate,
                            "enrolled": state.enrolled_voice is not None,
                        }
                    )
                elif mtype == "finish":
                    if session is not None and not session.finished:
                        result = await asyncio.to_thread(_finalize_live, session, engine)
                        await websocket.send_json(result)
                elif mtype == "reset":
                    if session is not None:
                        session.reset()
                        session = None

            elif msg.get("bytes") is not None and session is not None and not session.finished:
                pcm = np.frombuffer(msg["bytes"], dtype="<i2")
                if pcm.size == 0:
                    continue
                update = await asyncio.to_thread(session.push, (sample_rate, pcm))
                if update.limit_reached:
                    result = await asyncio.to_thread(_finalize_live, session, engine)
                    await websocket.send_json(result)
                else:
                    await websocket.send_json(
                        {
                            "type": "update",
                            "engine": engine,
                            "device": "CPU (ONNX INT8)" if engine == "voxlock" else state.device_label,
                            "input_seconds": round(update.input_seconds, 2),
                            "output_seconds": round(update.output_seconds, 2),
                            "processing_seconds": round(update.processing_seconds, 3),
                            "limit_reached": update.limit_reached,
                            "visualization": update.visualization,
                        }
                    )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        with contextlib.suppress(Exception):
            await websocket.send_json({"type": "error", "message": str(exc)})
    finally:
        if session is not None:
            session.reset()
