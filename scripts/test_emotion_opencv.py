#!/usr/bin/env python3
"""OpenCV-based test script for face detection and emotion recognition.

Usage:
    # Webcam (default)
    python scripts/test_emotion_opencv.py

    # Video file
    python scripts/test_emotion_opencv.py --source video.mp4

    # With specific device
    python scripts/test_emotion_opencv.py --device cuda:0

    # With different weights
    python scripts/test_emotion_opencv.py --face-weights resnet50 --emotion-weights enet_b2_8

Controls:
    q - Quit
    s - Save current frame
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# Emotion colors (BGR format for OpenCV)
EMOTION_COLORS = {
    "Anger": (0, 0, 255),  # Red
    "Contempt": (128, 0, 128),  # Purple
    "Disgust": (0, 128, 0),  # Green
    "Fear": (255, 0, 255),  # Magenta
    "Happiness": (0, 255, 255),  # Yellow
    "Neutral": (128, 128, 128),  # Gray
    "Sadness": (255, 0, 0),  # Blue
    "Surprise": (0, 165, 255),  # Orange
}

DEFAULT_COLOR = (0, 255, 0)  # Green fallback


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test face detection and emotion recognition with OpenCV preview"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: 0 for webcam, or path to video file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for inference: auto, cpu, cuda, cuda:0, mps",
    )
    parser.add_argument(
        "--face-weights",
        type=str,
        default="mobilenet0.25",
        choices=["mobilenet0.25", "resnet50"],
        help="Face detector weights",
    )
    parser.add_argument(
        "--emotion-weights",
        type=str,
        default="enet_b0_8_best_vgaf",
        choices=[
            "enet_b0_8_best_vgaf",
            "enet_b0_8_best_afew",
            "enet_b2_8",
            "enet_b0_8_va_mtl",
        ],
        help="Emotion recognizer weights",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Face detection confidence threshold",
    )
    parser.add_argument(
        "--runtime",
        type=str,
        default="auto",
        choices=["auto", "torch", "onnx", "trt"],
        help="Inference runtime",
    )
    parser.add_argument(
        "--no-emotion",
        action="store_true",
        help="Disable emotion detection (face detection only)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./captures",
        help="Directory to save captured frames",
    )
    return parser.parse_args()


class FPSCounter:
    """Rolling FPS counter."""

    def __init__(self, window_size: int = 30):
        self.timestamps = deque(maxlen=window_size)

    def tick(self) -> None:
        """Record a frame timestamp."""
        self.timestamps.append(time.perf_counter())

    def get_fps(self) -> float:
        """Calculate FPS from recent timestamps."""
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    font_scale: float = 0.6,
    color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
) -> None:
    """Draw text with a background rectangle for better visibility."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    x, y = position
    padding = 4

    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1,
    )

    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def main() -> None:
    """Main function."""
    args = parse_args()

    # Import models
    print("Loading models...")
    try:
        from online_face import FaceDetector
    except ImportError:
        print("Error: online_face not installed. Run: pip install online-face")
        return

    # Initialize face detector
    print(f"  Face detector: retinaface ({args.face_weights}) on {args.device}")
    face_detector = FaceDetector(
        "retinaface",
        weights=args.face_weights,
        device=args.device,
        runtime="trt",
        conf=args.conf,
        nms=0.4,
        postprocess="graph",
    )

    # Initialize emotion recognizer (optional)
    emotion_recognizer = None
    if not args.no_emotion:
        try:
            from online_emotion import EmotionRecognizer

            print(
                f"  Emotion recognizer: hsemotion ({args.emotion_weights}) on {args.device}"
            )
            emotion_recognizer = EmotionRecognizer(
                "hsemotion",
                weights=args.emotion_weights,
                device=args.device,
                runtime=args.runtime,
            )
        except ImportError:
            print("Warning: online_emotion not installed. Running face detection only.")

    print("Models loaded.\n")

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if args.source.isdigit():
        # Set webcam resolution and FPS for better quality and mjpeg streaming
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"Error: Could not open video source: {args.source}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video source: {args.source} ({width}x{height})")
    print("Press 'q' to quit, 's' to save frame\n")

    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # FPS counter
    fps_counter = FPSCounter()
    frame_count = 0
    aggregate_fps = 0.0

    start_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # End of video or error
                if isinstance(source, str):
                    print("End of video file.")
                break

            fps_counter.tick()
            frame_count += 1

            # Run face detection
            face_result = face_detector(frame)

            # Run emotion recognition if enabled and faces detected
            emotions = []
            if emotion_recognizer is not None and len(face_result.boxes) > 0:
                emotion_result = emotion_recognizer.predict_on_boxes(
                    frame, face_result.boxes
                )
                emotions = emotion_result.emotions

            # Draw annotations
            for i, (box, score) in enumerate(
                zip(face_result.boxes, face_result.scores)
            ):
                x1, y1, x2, y2 = map(int, box)

                # Get emotion info if available
                if i < len(emotions):
                    emo = emotions[i]
                    label = emo.label
                    confidence = float(emo.probs[emo.label_index])
                    color = EMOTION_COLORS.get(label, DEFAULT_COLOR)
                    text = f"{label} {confidence:.0%}"
                    if emo.valence is not None:
                        text += f" (V:{emo.valence:.2f})"
                    if emo.arousal is not None:
                        text += f" (A:{emo.arousal:.2f})"
                else:
                    color = DEFAULT_COLOR
                    text = f"Face {score:.0%}"

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Draw label above box
                draw_text_with_background(
                    frame,
                    text,
                    (x1, y1 - 8),
                    font_scale=0.6,
                    color=color,
                    bg_color=(0, 0, 0),
                )

            # Draw FPS counter
            fps = fps_counter.get_fps()
            aggregate_fps += fps
            fps_text = f"FPS: {fps:.1f}"
            # draw_text_with_background(
            #     frame,
            #     fps_text,
            #     (10, 30),
            #     font_scale=0.7,
            #     color=(0, 255, 0),
            #     bg_color=(0, 0, 0),
            # )

            # # Draw face count
            # face_count_text = f"Faces: {len(face_result.boxes)}"
            # draw_text_with_background(
            #     frame,
            #     face_count_text,
            #     (10, 60),
            #     font_scale=0.6,
            #     color=(255, 255, 255),
            #     bg_color=(0, 0, 0),
            # )

            # Show frame
            # cv2.imshow("Emotion Detection Test", frame)

            # Handle keyboard input
            # key = cv2.waitKey(1) & 0xFF
            # if key == ord("q"):
            #     print("Quit requested.")
            #     break
            # elif key == ord("s"):
            #     # Save frame
            #     filename = save_dir / f"frame_{frame_count:06d}.jpg"
            #     cv2.imwrite(str(filename), frame)
            #     print(f"Saved: {filename}")
            if frame_count % 30 == 0:
                print(
                    f"Frame {frame_count}: Detected {len(face_result.boxes)} faces, aggregate_fps: {aggregate_fps / 30:.1f}"
                )
                aggregate_fps = 0.0
    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        average_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        print(
            f"\nProcessed {frame_count} frames in {elapsed_time:.2f} seconds. Average FPS: {average_fps:.2f}"
        )
        cap.release()
        cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
