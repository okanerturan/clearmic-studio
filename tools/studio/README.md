# Voice Isolator Studio (browser tool)

Browser front-end for exercising the upstream Inworld Voice Isolator models
(offline + realtime) with VoxLock enrollment. Ported 2026-12-11 from the
ClearMic integration branch in the `voice-isolator` clone
(fork backup: `okanerturan/voice-isolator`, branch `clearmic-studio`);
this repo is now the only ClearMic home.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r tools/studio/requirements.txt
brew install bun   # only for server.ts; or serve public/ statically
./tools/studio/run.sh
# open http://127.0.0.1:3000
```

Weights download from Hugging Face (`inworld/voice-isolator`) on first use.
Drop your own clips into `demo/examples/` (wav/flac/mp3/ogg; gitignored) —
upstream demo clips are not redistributed here.

## Attribution

- `demo/example_audio.py` and `demo/live.py` are copied from
  [inworld-ai/voice-isolator](https://github.com/inworld-ai/voice-isolator)
  `demo/` (Apache-2.0, headers retained).
- `backend.py` is adapted from the ClearMic integration branch (MIT, this repo)
  and drives the upstream `inworld.voice_isolation` package.
- `engine/realtime_pipeline.py` (in `../../engine/`) is the MLX chained-pipeline
  experiment ported with this studio; the live daemon does not use it yet.
