#!/usr/bin/env python3
"""Simple GPU-accelerated video viewer for a Microsoft LifeCam (USB).

Uses OpenCV for capture/display and PyTorch for a trivial GPU pass.
"""

import argparse
import sys

import cv2
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-accelerated LifeCam viewer using PyTorch + OpenCV",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="OpenCV camera device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Requested capture FPS",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using torch device: {device}")

    cap = cv2.VideoCapture(args.device_index)
    if not cap.isOpened():
        print("Error: Unable to open camera device.", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    window_name = "LifeCam GPU Viewer (press q to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame.", file=sys.stderr)
                break

            # Convert frame to tensor on GPU (or CPU if CUDA unavailable)
            # OpenCV returns BGR uint8; convert to float, normalize, and back.
            frame_tensor = torch.from_numpy(frame).to(device=device, dtype=torch.float32)
            frame_tensor = frame_tensor / 255.0

            # Example GPU operation: simple gamma correction-like curve
            frame_tensor = torch.clamp(frame_tensor ** 0.9, 0.0, 1.0)

            # Move back to CPU for display
            output = (frame_tensor * 255.0).to(torch.uint8).cpu().numpy()

            cv2.imshow(window_name, output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
