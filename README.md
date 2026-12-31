# VizoLearn

Point a webcam at something, pick it, and hear a short lesson about it. YOLO11n and ByteTrack find and follow objects, BLIP describes the one you pick, and Qwen2.5-0.5B-Instruct writes the explanation and answers follow-up questions, typed or spoken.

<!-- Demo video: add the link here once it is recorded. -->

## Run it

Python 3.11 or newer (tested on 3.12), and Chrome or Edge for voice input.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The first lesson downloads BLIP and Qwen (about 2 GB).

If the GPU is not used (`torch.cuda.is_available()` is `False`), install a CUDA build of PyTorch. This one works with NVIDIA driver 525 or newer:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

## Run it with Docker

For a Linux host with an NVIDIA GPU, the NVIDIA Container Toolkit and Docker Compose 2.24 or newer:

```bash
docker compose up --build
```

Then open http://localhost:8501. The compose file relies on Linux host networking for the video stream; on Windows or macOS, run the app without Docker.

RTX 50-series cards need a newer CUDA build (driver 580 or newer):

```bash
docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132
```

Without a GPU:

```bash
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu -t vizolearn .
docker run --rm --network host -e STREAMLIT_SERVER_ADDRESS=127.0.0.1 vizolearn
```

## Measure speed

```bash
python scripts/benchmark.py --source 0      # your webcam
```

It writes `benchmark_results.md` with the per-frame latency and FPS of detection and tracking, and the time from picking an object to the lesson text. Camera capture, WebRTC and browser rendering are not included. Inside Docker it uses a sample image:

```bash
docker compose run --rm vizolearn python scripts/benchmark.py --out /tmp/results.md
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `VIZOLEARN_CONF` | `0.40` | Lowest detection confidence shown |
| `VIZOLEARN_IMGSZ` | `640` | YOLO input size |
| `VIZOLEARN_FRAME_MAX_WIDTH` | `960` | Wider camera frames are scaled down |
| `VIZOLEARN_ENABLE_VISION` | `1` | `0` skips BLIP |
| `VIZOLEARN_ENABLE_LLM` | `1` | `0` skips Qwen |
| `VIZOLEARN_VISION_MODEL` | `Salesforce/blip-image-captioning-base` | Captioning model |
| `VIZOLEARN_LLM_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Tutor model |

Docker Compose reads them from a `.env` file (copy `env.example`). Without Docker, export them first: `set -a; . ./.env; set +a`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

No camera, GPU or model download is needed.

## How it works

1. The browser sends webcam frames over WebRTC.
2. Each frame is resized, passed to YOLO11n with ByteTrack, and drawn with boxes.
3. A preview refreshes every 0.8 s. Click a box or a button to pick an object.
4. The crop, taken from the frame without boxes, goes to BLIP for a one-line description.
5. Qwen writes the lesson from the class name and description. Follow-ups include the lesson.
6. Reading aloud and speech recognition run in the browser.

```
app.py                 page, video processor, session state
src/detector.py        YOLO + ByteTrack
src/selection.py       click hit-testing and following one object
src/crop.py            padded crop of the picked object
src/vision.py          BLIP description
src/explain.py         Qwen lesson and answers
src/prompts.py         chat messages sent to Qwen
src/voice_ui.py        read-aloud and microphone components
src/frames.py          resizing and box drawing
src/config.py          environment settings
src/metrics.py         timing summaries
scripts/benchmark.py   speed measurement
tests/                 unit and app tests
```

`src/listen.py`, `src/speak.py` and `scripts/download_whisper_model.py` are optional offline speech experiments that the app does not use.

## Limits and privacy

- The tutor is a 0.5B model working from a class name and a caption, so it can be wrong.
- YOLO11n knows the 80 COCO classes only.
- Video goes between your browser and the machine running the app. WebRTC contacts a public STUN server to set up the connection.
- Voice input uses the browser's speech service, which in Chrome may send audio to Google.
- Browsers allow the camera only on `localhost` or over HTTPS.

## License

There is no license file yet. Ultralytics YOLO is AGPL-3.0, which affects how this project can be shared, so check that before choosing one.
