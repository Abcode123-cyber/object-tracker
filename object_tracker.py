#!/usr/bin/env python3
"""Camera app with COCO object tracking and hand-controlled UI modes."""

import argparse
import math
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import certifi
import cv2
import mediapipe as mp
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

MODEL_NAME = "yolo26n.pt"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
BUTTONS = {
    "object": (10, 10, 205, 58, "OBJECT TRACKING"),
    "hand": (215, 10, 405, 58, "HAND CONTROL"),
    "quit": (415, 10, 505, 58, "QUIT"),
}


def open_camera(index: int):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened():
        camera.release()
        return None
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


def find_cameras(max_index: int = 8):
    found = []
    for index in range(max_index):
        camera = open_camera(index)
        if camera is not None:
            ok, _ = camera.read()
            if ok:
                found.append(index)
            camera.release()
    return found


def choose_camera(indices):
    if not indices:
        raise RuntimeError(
            "No camera found. Connect/enable a camera and allow camera access "
            "for your terminal or Python app in macOS Settings."
        )
    print("Available cameras (the built-in camera is often index 0):")
    for position, index in enumerate(indices):
        print(f"  {position}: Camera {index}")
    while True:
        try:
            return indices[int(input("Choose a camera number: ").strip())]
        except (ValueError, IndexError):
            print("Enter one of the numbers shown above.")


def choose_mode():
    print("\nChoose what to do:")
    print("  1: Object detection and tracking")
    print("  2: Hand-controlled on-screen buttons")
    while True:
        choice = input("Choose mode (1 or 2): ").strip()
        if choice == "1":
            return "object"
        if choice == "2":
            return "hand"
        print("Enter 1 or 2.")


def draw_buttons(frame, active_mode):
    for name, (x1, y1, x2, y2, label) in BUTTONS.items():
        active = name == active_mode
        color = (45, 145, 40) if active else (55, 65, 75)
        if name == "quit":
            color = (45, 55, 175)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 235, 235), 1)
        cv2.putText(frame, label, (x1 + 9, y1 + 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def button_at(x, y):
    for name, (x1, y1, x2, y2, _) in BUTTONS.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return None


def on_mouse(event, x, y, flags, state):
    if event == cv2.EVENT_LBUTTONDOWN:
        selected = button_at(x, y)
        if selected == "quit":
            state["quit"] = True
        elif selected in ("object", "hand"):
            state["mode"] = selected


def load_hand_model():
    if not HAND_MODEL_PATH.exists():
        print("Downloading the hand landmark model (first hand-mode launch only)...")
        context = ssl.create_default_context(cafile=certifi.where())
        try:
            with urllib.request.urlopen(HAND_MODEL_URL, context=context, timeout=60) as response:
                HAND_MODEL_PATH.write_bytes(response.read())
        except Exception as error:
            HAND_MODEL_PATH.unlink(missing_ok=True)
            raise RuntimeError(
                "Could not securely download the MediaPipe hand model. "
                "Check your internet connection and Python certificates, then retry."
            ) from error

    def create(delegate):
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(HAND_MODEL_PATH), delegate=delegate
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return vision.HandLandmarker.create_from_options(options)

    try:
        landmarker = create(python.BaseOptions.Delegate.GPU)
        print("Hand tracking is using MediaPipe's GPU delegate.")
    except (RuntimeError, ValueError) as error:
        print(f"GPU delegate unavailable ({error}); using CPU for hand tracking.")
        landmarker = create(python.BaseOptions.Delegate.CPU)
    return landmarker


def draw_hand_landmarks(frame, landmarks):
    # MediaPipe's 21-point hand layout: wrist, thumb, then four finger chains.
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    ]
    height, width = frame.shape[:2]
    for start, end in connections:
        a, b = landmarks[start], landmarks[end]
        cv2.line(frame, (int(a.x * width), int(a.y * height)),
                 (int(b.x * width), int(b.y * height)), (80, 220, 80), 2)
    for landmark in landmarks:
        cv2.circle(frame, (int(landmark.x * width), int(landmark.y * height)),
                   4, (30, 80, 255), -1)


def main():
    parser = argparse.ArgumentParser(description="Live object tracking and hand-controlled buttons.")
    parser.add_argument("--camera", type=int, help="Camera index (for example, 0 or 1).")
    parser.add_argument("--mode", choices=("object", "hand"), help="Skip the startup mode menu.")
    parser.add_argument("--list-cameras", action="store_true", help="List camera indexes and exit.")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Object detection threshold from 0 to 1 (default: 0.35).")
    args = parser.parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")

    camera_indexes = find_cameras()
    if args.list_cameras:
        print("Available camera indexes:", ", ".join(map(str, camera_indexes)) if camera_indexes else "none")
        return

    mode = args.mode or choose_mode()
    camera_index = args.camera if args.camera is not None else choose_camera(camera_indexes)
    camera = open_camera(camera_index)
    if camera is None:
        raise RuntimeError(f"Could not open camera {camera_index}. Try --list-cameras or another --camera index.")

    state = {"mode": mode, "quit": False}
    window = "Vision Lab — Object Tracking + Hand Control"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse, state)

    object_model = None
    hand_landmarker = None
    last_timestamp_ms = 0
    last_pinch = False
    last_click_time = 0.0
    pointer = None
    previous_time = time.perf_counter()

    try:
        while not state["quit"]:
            ok, frame = camera.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            frame = cv2.flip(frame, 1)  # mirror view so hand motion feels natural
            current_mode = state["mode"]

            if current_mode == "object":
                if object_model is None:
                    device = "mps" if torch.backends.mps.is_available() else "cpu"
                    print(f"Loading {MODEL_NAME} on {device}.")
                    object_model = YOLO(MODEL_NAME)
                predictions = object_model.track(
                    frame, persist=True, tracker="bytetrack.yaml", imgsz=640,
                    conf=args.confidence, device=device, verbose=False,
                )
                view = predictions[0].plot()
                help_text = "Click a mode button, or press 1 / 2 to switch modes."
            else:
                if hand_landmarker is None:
                    hand_landmarker = load_hand_model()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                view = frame.copy()
                now = time.monotonic()
                pinching = False
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_hand_landmarks(view, landmarks)
                    height, width = view.shape[:2]
                    tip = landmarks[8]  # index fingertip controls the pointer
                    target = (int(tip.x * width), int(tip.y * height))
                    pointer = target if pointer is None else (
                        int(pointer[0] * 0.65 + target[0] * 0.35),
                        int(pointer[1] * 0.65 + target[1] * 0.35),
                    )
                    thumb = landmarks[4]
                    pinch_distance = math.hypot(thumb.x - tip.x, thumb.y - tip.y)
                    pinching = pinch_distance < 0.045
                    if pinching and not last_pinch and now - last_click_time > 0.35:
                        selected = button_at(*pointer)
                        if selected == "quit":
                            state["quit"] = True
                        elif selected in ("object", "hand"):
                            state["mode"] = selected
                        last_click_time = now
                    cv2.circle(view, pointer, 13, (255, 80, 20), 3)
                    cv2.circle(view, pointer, 4, (255, 80, 20), -1)
                else:
                    pointer = None
                last_pinch = pinching
                help_text = "Point with index finger; pinch thumb + index to press a button."

            now = time.perf_counter()
            fps = 1.0 / max(now - previous_time, 1e-9)
            previous_time = now
            cv2.putText(view, f"{fps:.1f} FPS", (12, 88), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (40, 230, 40), 2, cv2.LINE_AA)
            cv2.putText(view, help_text, (12, view.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            draw_buttons(view, state["mode"])
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key == ord("1"):
                state["mode"] = "object"
            elif key == ord("2"):
                state["mode"] = "hand"
    finally:
        camera.release()
        if hand_landmarker is not None:
            hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
