from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_DIR / ".cache"))

import cv2
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

EYE_CONFIGS = (
    {"corners": (33, 133), "upper": 159, "lower": 145},
    {"corners": (362, 263), "upper": 386, "lower": 374},
)
IRIS_GROUPS = (
    (468, 469, 470, 471, 472),
    (473, 474, 475, 476, 477),
)
PITCH_3D_MODEL = (
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
)
PITCH_LANDMARKS = (1, 152, 33, 263, 61, 291)
DEFAULT_MEDIAPIPE_TASK_MODEL = "face_landmarker_v2_with_blendshapes.task"
TEXT_COLOR = (240, 240, 240)
GOOD_COLOR = (80, 220, 120)
WARN_COLOR = (40, 160, 255)
BAD_COLOR = (80, 80, 255)


@dataclass
class DetectionResult:
    live_score: float | None
    face_detected: bool
    pitch: float | None = None
    yaw: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play rock music when you look down and pause when you look up."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Preferred webcam index. If it fails, fallback indices are tried automatically.",
    )
    parser.add_argument(
        "--music",
        type=Path,
        default=None,
        help="Path to an audio file. Defaults to the first .mp3/.wav/.ogg found in this folder.",
    )
    parser.add_argument(
        "--detector",
        choices=("auto", "mediapipe", "opencv"),
        default="auto",
        help="Detection backend. auto prefers the local MediaPipe task model and falls back to OpenCV if needed.",
    )
    parser.add_argument(
        "--down-threshold",
        type=float,
        default=None,
        help="Smoothed eye-position score required to start playback when using the OpenCV fallback.",
    )
    parser.add_argument(
        "--up-threshold",
        type=float,
        default=None,
        help="Smoothed eye-position score required to pause playback when using the OpenCV fallback.",
    )
    parser.add_argument(
        "--pitch-play-threshold",
        type=float,
        default=12.0,
        help="Pitch delta in degrees (relative to calibrated neutral) to classify LOOK DOWN and play.",
    )
    parser.add_argument(
        "--pitch-pause-threshold",
        type=float,
        default=-8.0,
        help="Pitch delta in degrees (relative to calibrated neutral) to classify LOOK UP and pause.",
    )
    parser.add_argument(
        "--pitch-calibration-frames",
        type=int,
        default=30,
        help="Number of initial face-tracked frames used to estimate neutral head pitch.",
    )
    parser.add_argument(
        "--yaw-play-threshold",
        type=float,
        default=18.0,
        help="Absolute yaw delta in degrees required to classify LOOK LEFT/RIGHT and play.",
    )
    parser.add_argument(
        "--yaw-center-threshold",
        type=float,
        default=8.0,
        help="Absolute yaw delta in degrees considered LOOK AT SCREEN and pause.",
    )
    parser.add_argument(
        "--score-play-delta-threshold",
        type=float,
        default=0.08,
        help="Eye-score delta from neutral required with pitch-down to trigger PLAY in pose mode.",
    )
    parser.add_argument(
        "--score-pause-delta-threshold",
        type=float,
        default=-0.05,
        help="Eye-score delta from neutral that triggers PAUSE in pose mode.",
    )
    parser.add_argument(
        "--decision-frames",
        type=int,
        default=4,
        help="Number of consecutive frames required before switching PLAY/PAUSE state.",
    )
    return parser.parse_args()


def unique_indices(preferred_index: int) -> list[int]:
    ordered = [preferred_index, 1, 0, 2]
    seen: set[int] = set()
    result: list[int] = []
    for index in ordered:
        if index not in seen:
            result.append(index)
            seen.add(index)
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


def find_audio_file(explicit_path: Path | None, folder: Path) -> Path:
    if explicit_path is not None:
        if explicit_path.exists():
            return explicit_path
        raise FileNotFoundError(f"Audio file not found: {explicit_path}")

    for extension in ("*.mp3", "*.wav", "*.ogg"):
        matches = sorted(folder.glob(extension))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "No audio file found. Put an .mp3, .wav, or .ogg file inside the Day 1 folder "
        "or pass --music /path/to/song.mp3."
    )


def average_point(landmarks, width: int, height: int, indices: tuple[int, ...]) -> tuple[float, float]:
    xs = [landmarks[index].x * width for index in indices]
    ys = [landmarks[index].y * height for index in indices]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def estimate_vertical_score(landmarks, width: int, height: int) -> float | None:
    eyes = []
    for config in EYE_CONFIGS:
        center_x, _ = average_point(landmarks, width, height, config["corners"])
        upper_y = landmarks[config["upper"]].y * height
        lower_y = landmarks[config["lower"]].y * height
        eyes.append((center_x, upper_y, lower_y))

    irises = [average_point(landmarks, width, height, group) for group in IRIS_GROUPS]
    eyes.sort(key=lambda item: item[0])
    irises.sort(key=lambda item: item[0])

    ratios: list[float] = []
    for (_, upper_y, lower_y), (_, iris_y) in zip(eyes, irises):
        eye_height = lower_y - upper_y
        if eye_height <= 1.0:
            continue
        ratio = (iris_y - upper_y) / eye_height
        ratios.append(max(0.0, min(1.0, ratio)))

    if not ratios:
        return None

    return sum(ratios) / len(ratios)


def estimate_head_pose(landmarks, width: int, height: int) -> tuple[float | None, float | None]:
    image_points = []
    for landmark_index in PITCH_LANDMARKS:
        landmark = landmarks[landmark_index]
        image_points.append((landmark.x * width, landmark.y * height))

    focal_length = float(width)
    model_points = np.array(PITCH_3D_MODEL, dtype=np.float64)
    image_points = np.array(image_points, dtype=np.float64)
    camera_matrix = np.array(
        (
            (focal_length, 0.0, width / 2.0),
            (0.0, focal_length, height / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None, None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    return float(angles[0]), float(angles[1])


class MediaPipeTaskFaceLandmarker:
    name = "MediaPipe Face Landmarker"
    default_down_threshold = 0.64
    default_up_threshold = 0.52

    def __init__(self, model_path: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = model_path.resolve()
        Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
        Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

        if not model_path.exists():
            raise RuntimeError(
                f"MediaPipe task model not found: {model_path.name}. "
                f"Place {DEFAULT_MEDIAPIPE_TASK_MODEL} in the Day 1 folder."
            )

        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=python.BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
        )

    def detect(self, frame) -> DetectionResult:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        results = self._landmarker.detect_for_video(
            mp_image,
            int(time.monotonic() * 1000),
        )
        frame_height, frame_width = frame.shape[:2]

        if not results.face_landmarks:
            return DetectionResult(live_score=None, face_detected=False, pitch=None, yaw=None)

        face_landmarks = results.face_landmarks[0]
        live_score = estimate_vertical_score(face_landmarks, frame_width, frame_height)
        pitch, yaw = estimate_head_pose(face_landmarks, frame_width, frame_height)
        return DetectionResult(live_score=live_score, face_detected=True, pitch=pitch, yaw=yaw)

    def close(self) -> None:
        self._landmarker.close()


class OpenCVEyeGazeDetector:
    name = "OpenCV Eye Tracker"
    default_down_threshold = 0.58
    default_up_threshold = 0.45

    def __init__(self) -> None:
        cascade_root = Path(cv2.data.haarcascades)
        self._face_cascade = cv2.CascadeClassifier(
            str(cascade_root / "haarcascade_frontalface_default.xml")
        )
        self._eye_cascade = cv2.CascadeClassifier(
            str(cascade_root / "haarcascade_eye_tree_eyeglasses.xml")
        )
        self._eye_fallback = cv2.CascadeClassifier(str(cascade_root / "haarcascade_eye.xml"))

        if self._face_cascade.empty() or self._eye_cascade.empty() or self._eye_fallback.empty():
            raise RuntimeError("Failed to load OpenCV Haar cascades.")

    def detect(self, frame) -> DetectionResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(140, 140),
        )
        if len(faces) == 0:
            return DetectionResult(live_score=None, face_detected=False, pitch=None, yaw=None)

        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        face_roi = gray[y : y + h, x : x + w]
        eye_band = face_roi[: max(1, int(h * 0.6)), :]

        eyes = self._eye_cascade.detectMultiScale(
            eye_band,
            scaleFactor=1.08,
            minNeighbors=10,
            minSize=(26, 18),
        )
        if len(eyes) == 0:
            eyes = self._eye_fallback.detectMultiScale(
                eye_band,
                scaleFactor=1.08,
                minNeighbors=8,
                minSize=(26, 18),
            )

        chosen_eyes = self._select_eyes(eyes)
        if not chosen_eyes:
            return DetectionResult(live_score=None, face_detected=True, pitch=None, yaw=None)

        scores = []
        for ex, ey, ew, eh in chosen_eyes:
            eye_roi = eye_band[ey : ey + eh, ex : ex + ew]
            score = self._estimate_pupil_vertical(eye_roi)
            if score is not None:
                scores.append(score)

        live_score = float(sum(scores) / len(scores)) if scores else None
        return DetectionResult(live_score=live_score, face_detected=True, pitch=None, yaw=None)

    def close(self) -> None:
        return None

    @staticmethod
    def _select_eyes(eyes) -> list[tuple[int, int, int, int]]:
        candidates = sorted(eyes, key=lambda rect: rect[2] * rect[3], reverse=True)[:6]
        if not candidates:
            return []

        candidates = sorted(candidates, key=lambda rect: rect[0] + (rect[2] / 2.0))
        if len(candidates) == 1:
            return [tuple(int(value) for value in candidates[0])]

        left = candidates[0]
        right = candidates[-1]
        if right[0] - left[0] < 20:
            return [tuple(int(value) for value in left)]

        return [
            tuple(int(value) for value in left),
            tuple(int(value) for value in right),
        ]

    @staticmethod
    def _estimate_pupil_vertical(eye_roi) -> float | None:
        if eye_roi.size == 0:
            return None

        eye_roi = cv2.GaussianBlur(eye_roi, (7, 7), 0)
        height, width = eye_roi.shape[:2]
        y0 = int(height * 0.12)
        y1 = int(height * 0.88)
        x0 = int(width * 0.10)
        x1 = int(width * 0.90)
        core = eye_roi[y0:y1, x0:x1]
        if core.size == 0:
            return None

        cutoff = float(np.percentile(core, 22))
        ys, xs = np.where(core <= cutoff)
        if len(xs) < 12:
            return None

        weights = 255.0 - core[ys, xs].astype(np.float64) + 1.0
        weighted_y = float(np.average(ys + y0, weights=weights))
        return max(0.0, min(1.0, weighted_y / height))


def create_detector(mode: str, project_dir: Path):
    model_path = project_dir / DEFAULT_MEDIAPIPE_TASK_MODEL

    if mode == "opencv":
        return OpenCVEyeGazeDetector(), None

    if mode == "mediapipe":
        return MediaPipeTaskFaceLandmarker(model_path), None

    try:
        return MediaPipeTaskFaceLandmarker(model_path), None
    except Exception as error:
        return OpenCVEyeGazeDetector(), f"MediaPipe unavailable, using OpenCV fallback: {error}"


def set_music_state(should_play: bool, has_started: bool, is_playing: bool) -> tuple[bool, bool]:
    if should_play and not is_playing:
        if not has_started:
            pygame.mixer.music.play(-1)
            return True, True
        pygame.mixer.music.unpause()
        return True, True

    if not should_play and is_playing:
        pygame.mixer.music.pause()
        return has_started, False

    return has_started, is_playing


def draw_text(frame, text: str, y: int, color: tuple[int, int, int]) -> None:
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    project_dir = PROJECT_DIR

    try:
        audio_path = find_audio_file(args.music, project_dir)
        capture, camera_index = open_camera(args.camera)
        detector, detector_note = create_detector(args.detector, project_dir)
    except (FileNotFoundError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1

    down_threshold = (
        detector.default_down_threshold if args.down_threshold is None else args.down_threshold
    )
    up_threshold = detector.default_up_threshold if args.up_threshold is None else args.up_threshold
    if up_threshold >= down_threshold:
        print("--up-threshold must be lower than --down-threshold.", file=sys.stderr)
        capture.release()
        return 1
    if args.pitch_pause_threshold >= args.pitch_play_threshold:
        print("--pitch-pause-threshold must be lower than --pitch-play-threshold.", file=sys.stderr)
        capture.release()
        return 1
    if args.pitch_calibration_frames <= 0:
        print("--pitch-calibration-frames must be greater than 0.", file=sys.stderr)
        capture.release()
        return 1
    if args.yaw_center_threshold < 0 or args.yaw_play_threshold < 0:
        print("--yaw-center-threshold and --yaw-play-threshold must be non-negative.", file=sys.stderr)
        capture.release()
        return 1
    if args.yaw_center_threshold >= args.yaw_play_threshold:
        print("--yaw-center-threshold must be lower than --yaw-play-threshold.", file=sys.stderr)
        capture.release()
        return 1
    if args.score_pause_delta_threshold >= args.score_play_delta_threshold:
        print("--score-pause-delta-threshold must be lower than --score-play-delta-threshold.", file=sys.stderr)
        capture.release()
        return 1
    if args.decision_frames <= 0:
        print("--decision-frames must be greater than 0.", file=sys.stderr)
        capture.release()
        return 1

    try:
        pygame.mixer.init()
        pygame.mixer.music.load(str(audio_path))
    except pygame.error as error:
        print(f"Audio init failed: {error}", file=sys.stderr)
        capture.release()
        detector.close()
        return 1

    print(f"Camera index: {camera_index}")
    print(f"Audio file: {audio_path.name}")
    print(f"Detector: {detector.name}")
    print(f"OpenCV score play threshold: {down_threshold:.2f}")
    print(f"OpenCV score pause threshold: {up_threshold:.2f}")
    print(f"Pitch DOWN threshold (delta): {args.pitch_play_threshold:.1f} deg")
    print(f"Pitch UP threshold (delta): {args.pitch_pause_threshold:.1f} deg")
    print(f"Yaw PLAY threshold (|delta|): {args.yaw_play_threshold:.1f} deg")
    print(f"Yaw SCREEN threshold (|delta|): {args.yaw_center_threshold:.1f} deg")
    print(f"Score PLAY threshold (delta): {args.score_play_delta_threshold:.3f}")
    print(f"Score PAUSE threshold (delta): {args.score_pause_delta_threshold:.3f}")
    print(f"Decision frames: {args.decision_frames}")
    print(f"Pitch calibration frames: {args.pitch_calibration_frames}")
    if detector_note:
        print(detector_note)
    print("Press q to quit.")

    smoothed_score: float | None = None
    smoothed_pitch: float | None = None
    smoothed_yaw: float | None = None
    neutral_score: float | None = None
    neutral_pitch: float | None = None
    neutral_yaw: float | None = None
    calibration_count = 0
    has_started_music = False
    is_playing = False
    pending_state: bool | None = None
    pending_frames = 0
    last_face_time = time.monotonic()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Frame read failed. Exiting.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)
            detection = detector.detect(frame)

            live_score = detection.live_score
            pitch = detection.pitch
            yaw = detection.yaw
            face_detected = detection.face_detected

            if face_detected:
                last_face_time = time.monotonic()

            if live_score is not None:
                if smoothed_score is None:
                    smoothed_score = live_score
                else:
                    smoothed_score = (smoothed_score * 0.7) + (live_score * 0.3)
            if pitch is not None:
                if smoothed_pitch is None:
                    smoothed_pitch = pitch
                else:
                    smoothed_pitch = (smoothed_pitch * 0.7) + (pitch * 0.3)
            if yaw is not None:
                if smoothed_yaw is None:
                    smoothed_yaw = yaw
                else:
                    smoothed_yaw = (smoothed_yaw * 0.7) + (yaw * 0.3)

            pitch_delta = None
            yaw_delta = None
            score_delta = None
            is_calibrated = calibration_count >= args.pitch_calibration_frames
            if (
                pitch is not None
                and yaw is not None
                and live_score is not None
                and calibration_count < args.pitch_calibration_frames
            ):
                if neutral_pitch is None:
                    neutral_pitch = pitch
                else:
                    neutral_pitch = (neutral_pitch * 0.9) + (pitch * 0.1)
                if neutral_yaw is None:
                    neutral_yaw = yaw
                else:
                    neutral_yaw = (neutral_yaw * 0.9) + (yaw * 0.1)
                if neutral_score is None:
                    neutral_score = live_score
                else:
                    neutral_score = (neutral_score * 0.9) + (live_score * 0.1)
                calibration_count += 1
                is_calibrated = calibration_count >= args.pitch_calibration_frames

            if smoothed_pitch is not None and neutral_pitch is not None and is_calibrated:
                pitch_delta = smoothed_pitch - neutral_pitch
            if smoothed_yaw is not None and neutral_yaw is not None and is_calibrated:
                yaw_delta = smoothed_yaw - neutral_yaw
            if smoothed_score is not None and neutral_score is not None and is_calibrated:
                score_delta = smoothed_score - neutral_score

            control_mode = "score"
            gesture = "NO_TRACK"
            desired_state: bool | None = None
            if pitch_delta is not None and yaw_delta is not None:
                control_mode = "pose_delta"
                down_candidate = (
                    pitch_delta >= args.pitch_play_threshold
                    and score_delta is not None
                    and score_delta >= args.score_play_delta_threshold
                )
                up_candidate = (
                    pitch_delta <= args.pitch_pause_threshold
                    or (score_delta is not None and score_delta <= args.score_pause_delta_threshold)
                )
                side_candidate = abs(yaw_delta) >= args.yaw_play_threshold
                screen_candidate = abs(yaw_delta) <= args.yaw_center_threshold

                if up_candidate:
                    gesture = "LOOK_UP"
                    desired_state = False
                elif screen_candidate:
                    gesture = "LOOK_SCREEN"
                    desired_state = False
                elif down_candidate:
                    gesture = "LOOK_DOWN"
                    desired_state = True
                elif side_candidate:
                    gesture = "LOOK_LEFT_RIGHT"
                    desired_state = True
                else:
                    gesture = "TRANSITION"
            elif smoothed_score is not None:
                control_mode = "score"
                if smoothed_score >= down_threshold:
                    gesture = "LOOK_DOWN"
                    desired_state = True
                elif smoothed_score <= up_threshold:
                    gesture = "LOOK_UP_SCREEN"
                    desired_state = False
                else:
                    gesture = "TRANSITION"

            if desired_state is None:
                pending_state = None
                pending_frames = 0
            else:
                if pending_state == desired_state:
                    pending_frames += 1
                else:
                    pending_state = desired_state
                    pending_frames = 1

                if pending_frames >= args.decision_frames and desired_state != is_playing:
                    has_started_music, is_playing = set_music_state(
                        desired_state,
                        has_started_music,
                        is_playing,
                    )
                    pending_state = None
                    pending_frames = 0

            if time.monotonic() - last_face_time > 1.0:
                has_started_music, is_playing = set_music_state(False, has_started_music, is_playing)
                pending_state = None
                pending_frames = 0

            status_color = GOOD_COLOR if is_playing else WARN_COLOR
            face_color = GOOD_COLOR if face_detected else BAD_COLOR
            score_text = "n/a" if smoothed_score is None else f"{smoothed_score:.3f}"
            delta_text = "n/a" if pitch_delta is None else f"{pitch_delta:+.1f} deg"
            yaw_delta_text = "n/a" if yaw_delta is None else f"{yaw_delta:+.1f} deg"
            score_delta_text = "n/a" if score_delta is None else f"{score_delta:+.3f}"
            calibration_text = (
                "calibrated"
                if calibration_count >= args.pitch_calibration_frames
                else f"calibrating {calibration_count}/{args.pitch_calibration_frames}"
            )
            debounce_text = (
                "idle"
                if pending_state is None
                else f"{pending_frames}/{args.decision_frames}"
            )

            draw_text(frame, "Gesture: DOWN/LEFT-RIGHT=PLAY | UP/SCREEN=PAUSE", 30, TEXT_COLOR)
            draw_text(frame, f"Face tracking: {'ON' if face_detected else 'OFF'} | {calibration_text}", 58, face_color)
            draw_text(frame, f"Gesture: {gesture} | Music: {'PLAYING' if is_playing else 'PAUSED'}", 86, status_color)
            draw_text(
                frame,
                f"Pitch delta: {delta_text} | Yaw delta: {yaw_delta_text} | Score delta: {score_delta_text}",
                114,
                TEXT_COLOR,
            )
            draw_text(
                frame,
                f"Mode: {control_mode.upper()} | Debounce: {debounce_text} | Score: {score_text}",
                142,
                TEXT_COLOR,
            )
            draw_text(frame, "Press q to quit", 170, TEXT_COLOR)

            cv2.imshow("RockLook - BUILDCORED ORCAS Day 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        detector.close()
        capture.release()
        cv2.destroyAllWindows()
        pygame.mixer.music.stop()
        pygame.mixer.quit()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
