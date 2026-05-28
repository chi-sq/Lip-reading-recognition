"""CLI inference for lip reading model.

Usage:
    python scripts/infer.py --video path/to/video.mp4
    python scripts/infer.py --camera  # real-time webcam
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from src.utils.config import load_config
from src.inference.pipeline import LipReadingPipeline


def infer_video(pipeline: LipReadingPipeline, video_path: str) -> None:
    print(f"Processing: {video_path}")
    text = pipeline.predict_from_video(video_path)
    print(f"Result: {text}")


def infer_camera(pipeline: LipReadingPipeline) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    print("Real-time lip reading (press 'q' to quit)...")
    buffer = []
    buffer_max = pipeline.config.model.encoder.clip_length

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks = pipeline.detector.detect_landmarks(frame)
        if landmarks is not None:
            lip = pipeline.detector.extract_lip_roi(
                frame, landmarks, tuple(pipeline.config.data.lip_size)
            )
            buffer.append(lip)
        else:
            buffer.append(
                np.zeros(tuple(pipeline.config.data.lip_size), dtype=np.uint8)
            )

        if len(buffer) > buffer_max:
            buffer.pop(0)

        if landmarks is not None:
            lip_points = landmarks[61:62, :2].astype(np.int32)
            cv2.polylines(frame, [lip_points], True, (0, 255, 0), 1)

        cv2.imshow("Camera", frame)

        if len(buffer) == buffer_max and len(buffer) % 25 == 0:
            text = pipeline.predict_from_lip_frames(np.array(buffer))
            print(f"\rPrediction: {text}", end="", flush=True)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pipeline.release()
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(description="Lip reading inference")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--camera", action="store_true", help="Use webcam")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--encoder", type=str, help="Path to encoder weights")
    parser.add_argument("--decoder", type=str, help="Path to decoder weights")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = LipReadingPipeline(config, device=config.inference.device)

    if args.encoder and args.decoder:
        pipeline.load_weights(args.encoder, args.decoder)

    if args.camera:
        infer_camera(pipeline)
    elif args.video:
        infer_video(pipeline, args.video)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
