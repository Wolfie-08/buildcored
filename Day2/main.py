from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_DIR / ".cache"))

MODEL_FILE = "hand_landmarker.task"
TEXT_COLOR = (240, 240, 240)
GOOD_COLOR = (80, 220, 120)
WARN_COLOR = (40, 160, 255)


@dataclass
class HandState:
    hand_detected: bool
    index_tip: tuple[int, int] | None
    thumb_tip: tuple[int, int] | None
    pinch_ratio: float | None


class HandTracker:
    def __init__(self, model_path: Path, max_num_hands: int = 1) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if not model_path.exists():
            raise RuntimeError(
                f"Model not found: {model_path.name}\n"
                "Download it with:\n"
                "curl -L -o hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )

        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(model_path.resolve()),
                    delegate=python.BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
            )
        )

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandState:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return HandState(hand_detected=False, index_tip=None, thumb_tip=None, pinch_ratio=None)

        landmarks = result.hand_landmarks[0]
        h, w = frame_bgr.shape[:2]

        index = landmarks[8]
        thumb = landmarks[4]
        wrist = landmarks[0]
        index_mcp = landmarks[5]

        index_px = (int(index.x * w), int(index.y * h))
        thumb_px = (int(thumb.x * w), int(thumb.y * h))
        wrist_px = (float(wrist.x * w), float(wrist.y * h))
        index_mcp_px = (float(index_mcp.x * w), float(index_mcp.y * h))

        pinch_distance = float(np.hypot(index_px[0] - thumb_px[0], index_px[1] - thumb_px[1]))
        hand_scale = float(np.hypot(wrist_px[0] - index_mcp_px[0], wrist_px[1] - index_mcp_px[1]))
        pinch_ratio = (pinch_distance / hand_scale) if hand_scale > 1.0 else None

        return HandState(
            hand_detected=True,
            index_tip=index_px,
            thumb_tip=thumb_px,
            pinch_ratio=pinch_ratio,
        )

    def close(self) -> None:
        self._landmarker.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AirCanvas: pinch thumb + index to draw in real-time."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Preferred webcam index. If it fails, fallback indices are tried automatically.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(MODEL_FILE),
        help="Path to MediaPipe Hand Landmarker model (.task).",
    )
    parser.add_argument(
        "--pinch-on-threshold",
        type=float,
        default=0.45,
        help="Pinch ratio threshold to start drawing (lower means tighter pinch needed).",
    )
    parser.add_argument(
        "--pinch-off-threshold",
        type=float,
        default=0.60,
        help="Pinch ratio threshold to stop drawing (must be higher than --pinch-on-threshold).",
    )
    parser.add_argument(
        "--thickness",
        type=int,
        default=5,
        help="Stroke thickness.",
    )
    parser.add_argument(
        "--max-num-hands",
        type=int,
        default=1,
        help="Maximum hands to track.",
    )
    return parser.parse_args()


def unique_indices(preferred_index: int) -> list[int]:
    ordered = [preferred_index, 1, 0, 2]
    seen: set[int] = set()
    result: list[int] = []
    for index in ordered:
        if index not in seen:
            seen.add(index)
            result.append(index)
    return result


def open_camera(preferred_index: int) -> tuple[cv2.VideoCapture, int]:
    for camera_index in unique_indices(preferred_index):
        capture = cv2.VideoCapture(camera_index)
        if capture.isOpened():
            return capture, camera_index
        capture.release()
    raise RuntimeError(
        "Could not open a webcam. Try --camera 1 if your laptop camera is not on index 0."
    )


def draw_text(frame: np.ndarray, text: str, y: int, color: tuple[int, int, int]) -> None:
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def main() -> int:
    args = parse_args()

    if args.pinch_on_threshold <= 0 or args.pinch_off_threshold <= 0:
        print("Pinch thresholds must be positive.", file=sys.stderr)
        return 1
    if args.pinch_off_threshold <= args.pinch_on_threshold:
        print("--pinch-off-threshold must be higher than --pinch-on-threshold.", file=sys.stderr)
        return 1
    if args.thickness <= 0:
        print("--thickness must be greater than 0.", file=sys.stderr)
        return 1
    if args.max_num_hands <= 0:
        print("--max-num-hands must be greater than 0.", file=sys.stderr)
        return 1

    try:
        capture, camera_index = open_camera(args.camera)
        tracker = HandTracker(model_path=PROJECT_DIR / args.model, max_num_hands=args.max_num_hands)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1

    colors: dict[str, tuple[int, int, int]] = {
        "RED": (40, 40, 255),
        "BLUE": (255, 120, 40),
        "GREEN": (60, 220, 60),
    }
    active_color_name = "RED"
    strokes: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    previous_point: tuple[int, int] | None = None
    is_pinching = False
    smoothed_ratio: float | None = None

    print(f"Camera index: {camera_index}")
    print(f"Model: {(PROJECT_DIR / args.model).name}")
    print(f"Pinch on threshold: {args.pinch_on_threshold:.2f}")
    print(f"Pinch off threshold: {args.pinch_off_threshold:.2f}")
    print("Controls: 1=RED 2=BLUE 3=GREEN C=clear Q=quit")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Frame read failed. Exiting.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)
            hand_state = tracker.detect(frame, int(time.monotonic() * 1000))
            ratio = hand_state.pinch_ratio

            if ratio is not None:
                if smoothed_ratio is None:
                    smoothed_ratio = ratio
                else:
                    smoothed_ratio = (smoothed_ratio * 0.7) + (ratio * 0.3)
            else:
                smoothed_ratio = None

            if smoothed_ratio is None:
                is_pinching = False
            elif is_pinching:
                is_pinching = smoothed_ratio <= args.pinch_off_threshold
            else:
                is_pinching = smoothed_ratio <= args.pinch_on_threshold

            if is_pinching and hand_state.index_tip is not None:
                if previous_point is not None:
                    strokes.append((previous_point, hand_state.index_tip, colors[active_color_name]))
                previous_point = hand_state.index_tip
            else:
                previous_point = None

            canvas = np.zeros_like(frame)
            for p0, p1, color in strokes:
                cv2.line(canvas, p0, p1, color, args.thickness, cv2.LINE_AA)

            output = cv2.addWeighted(frame, 1.0, canvas, 1.0, 0.0)

            if hand_state.thumb_tip is not None:
                cv2.circle(output, hand_state.thumb_tip, 6, (0, 255, 255), -1)
            if hand_state.index_tip is not None:
                cv2.circle(output, hand_state.index_tip, 7, colors[active_color_name], -1)
            if hand_state.thumb_tip is not None and hand_state.index_tip is not None:
                cv2.line(output, hand_state.thumb_tip, hand_state.index_tip, (80, 200, 240), 2, cv2.LINE_AA)

            status_color = GOOD_COLOR if is_pinching else WARN_COLOR
            ratio_text = "n/a" if smoothed_ratio is None else f"{smoothed_ratio:.3f}"
            draw_text(output, "Pinch to DRAW | Release to STOP", 30, TEXT_COLOR)
            draw_text(output, "Keys: 1=RED 2=BLUE 3=GREEN C=clear Q=quit", 58, TEXT_COLOR)
            draw_text(
                output,
                f"Hand: {'ON' if hand_state.hand_detected else 'OFF'} | Pinch: {'YES' if is_pinching else 'NO'} | Ratio: {ratio_text}",
                86,
                status_color,
            )
            draw_text(
                output,
                f"Active color: {active_color_name} | Strokes: {len(strokes)} | On/Off: {args.pinch_on_threshold:.2f}/{args.pinch_off_threshold:.2f}",
                114,
                TEXT_COLOR,
            )

            cv2.imshow("AirCanvas - BUILDCORED ORCAS Day 2", output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("1"):
                active_color_name = "RED"
            elif key == ord("2"):
                active_color_name = "BLUE"
            elif key == ord("3"):
                active_color_name = "GREEN"
            elif key == ord("c"):
                strokes.clear()
                previous_point = None
    finally:
        tracker.close()
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
