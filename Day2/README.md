# AirCanvas — BUILDCORED ORCAS Day 2

## What it does

🤏 Pinch thumb + index finger → draw in real time  
✋ Release fingers → stop drawing  
🎥 Live webcam hand tracking with MediaPipe Hands (Tasks API)  
🎨 Multiple colors (`1` red, `2` blue, `3` green) + clear canvas (`c`)

## Hardware concept

This mirrors coordinate mapping + sampling in touch hardware: the webcam provides X/Y points, pinch acts like a touch contact signal, and the loop samples those points over time to form strokes. It is the same idea as reading a resistive touchscreen via ADC and plotting coordinates.

## Screenshot / GIF

Add a screenshot or 5-second GIF after your demo run.

Suggested filename:

```text
demo.gif
```

<!-- Tip: Use a tool like peek (Linux), Gifox (Mac), or ScreenToGif (Windows) -->

## What I would do differently

I would add stroke smoothing (Bezier or moving-average points) and a color palette UI on-screen so controls are mouse-free.

## Run it

```bash
cd Day2
python3.13 -m pip install -r requirements.txt
```

Download the MediaPipe hand model into this folder:

```bash
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Run:

```bash
python3.13 main.py
```

If webcam is not index `0`:

```bash
python3.13 main.py --camera 1
```

## Notes

- Pinch start/stop uses hysteresis thresholds to reduce flicker.
- If drawing flickers, increase `--pinch-on-threshold` and `--pinch-off-threshold` slightly.
- Strokes are stored in memory and redrawn each frame, so the canvas does not disappear when your hand moves.
- Press `q` to quit.

## Troubleshooting

- Hand not detected: improve lighting and keep your hand centered in frame.
- Drawing flickers: try `python3.13 main.py --pinch-on-threshold 0.50 --pinch-off-threshold 0.68`.
- Canvas clears unexpectedly: make sure you are not pressing `c`.
