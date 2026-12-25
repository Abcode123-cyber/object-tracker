# Live Object Tracking and Hand Control

A Python camera app with two selectable modes:

1. **Object tracking** uses a small YOLO model pretrained on COCO to detect common objects and ByteTrack to follow detections between frames.
2. **Hand control** uses MediaPipe's hand landmark model. Point with your index finger to move a pointer over the app's on-screen buttons; pinch your thumb and index finger together to press one.

The hand pointer controls buttons inside this app's camera window. To control the real Mac cursor with gestures, see [hand-gesture-control](https://github.com/Abcode123-cyber/hand-gesture-control).

## Setup on an M1 Mac

In Terminal, enter this folder and create an isolated Python environment:

```sh
git clone https://github.com/Abcode123-cyber/object-tracker.git
cd object-tracker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Start the app

```sh
python object_tracker.py
```

Choose mode `1` for object detection and tracking, or `2` for hand control. Then choose a camera. On first use, YOLO downloads its weights in object mode; MediaPipe downloads its hand landmark model in hand mode. Allow camera access for Terminal if macOS asks.

In the video window, click the **OBJECT TRACKING**, **HAND CONTROL**, or **QUIT** buttons with your mouse. In hand mode, point at one of those buttons and pinch thumb and index finger to press it. You can also press `1` or `2` to switch modes and `q` or Escape to exit.

## Camera selection

```sh
python object_tracker.py --list-cameras
python object_tracker.py --camera 0 --mode object
python object_tracker.py --camera 0 --mode hand
```

The built-in camera is often index 0; an external camera may have a different index. Restart the app after connecting a camera and list cameras again.

## Notes

- The COCO model recognizes 80 common categories; it does not recognize every possible object.
- Tracking IDs or hand control can be affected by occlusion, poor lighting, distance, and fast movement.
- Object detection uses Apple Metal (MPS) when PyTorch reports it available. Hand tracking tries MediaPipe's GPU delegate and falls back to CPU if unavailable.
- Review Ultralytics license terms before distributing or using YOLO in a closed-source commercial product.
