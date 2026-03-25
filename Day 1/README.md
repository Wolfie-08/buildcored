# RockLook — BUILDCORED ORCAS Day 1

## What it does

RockLook watches your face through the webcam, estimates whether your eyes are drifting downward, and starts looping a rock track when the score crosses a threshold. Looking back up pauses the music.

## Hardware concept

This mirrors a basic hardware control chain: webcam as the sensor, a threshold check as the logic block, and audio playback as the actuator. It is the same pattern as a tilt sensor driving a relay, just implemented in software.

## Screenshot / GIF

Add a screenshot or 5-second GIF here after your demo run.

Suggested filename:

```text
demo.gif
```

<!-- Tip: Use a tool like peek (Linux), Gifox (Mac), or ScreenToGif (Windows) -->

## What I would do differently

I would add a short calibration phase so the down/up thresholds adapt to each person, camera height, and lighting setup instead of relying on fixed defaults.

## Run it

```bash
cd "Day 1"
python3.13 -m pip install -r requirements.txt
```

Put any `.mp3`, `.wav`, or `.ogg` file inside this folder, then run:

```bash
python3.13 main.py
```

If your webcam is not on index `0`, try:

```bash
python3.13 main.py --camera 1
```

If you want to force the OpenCV fallback detector:

```bash
python3.13 main.py --detector opencv
```

If you want to force the local MediaPipe task backend:

```bash
python3.13 main.py --detector mediapipe
```

## Notes

- Thresholds are shown directly on the video feed.
- Default thresholds depend on the detector backend.
- The preferred backend is now the local MediaPipe task model file `face_landmarker_v2_with_blendshapes.task`.
- MediaPipe mode now uses head pitch by default: play at `>= 30°`, pause at `<= 18°`.
- You can tune sensitivity with `--pitch-play-threshold`, `--pitch-pause-threshold`, `--down-threshold`, and `--up-threshold`.
- On this machine, packages are currently installed under `python3.13`, while `python3` points to Python `3.14`.
- `main.py` uses the MediaPipe Tasks API on Python `3.13`, so it does not rely on the missing `mp.solutions.FaceMesh` API.
- Press `q` to quit.

## Troubleshooting

- Webcam not found: try `python3.13 main.py --camera 1`.
- MediaPipe backend errors: make sure `face_landmarker_v2_with_blendshapes.task` is present in `Day 1/`, or use `python3.13 main.py --detector opencv`.
- No audio: put any `.mp3`, `.wav`, or `.ogg` file in `Day 1/` or pass `--music /path/to/song.mp3`.
