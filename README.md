# Time Stone

Control video playback with hand gestures in real time. Time Stone uses a webcam and MediaPipe's Hand Landmarker model to track hand landmarks, then sends keyboard seek commands to the media player.

## How it works

The project is currently designed for **VLC Media Player**. With VLC focused, show your hand to the webcam and turn it toward the right to seek forward or toward the left to seek backward—like opening your palm and using a “time-bending” gesture. The prototype translates detected hand landmarks into the standard Right and Left arrow-key presses, which VLC uses for seeking.

The current gesture recognition is an early landmark-based prototype; its thresholds and gesture detection may need tuning for your camera, lighting, and hand position. The keyboard commands are sent to the active application, so keep VLC focused while using Time Stone.

## Requirements

- Python
- A webcam
- VLC Media Player
- The dependencies listed in `requirements.txt`

## Run

1. Install the dependencies with `pip install -r requirements.txt`.
2. Make sure `hand_landmarker.task` is in the project folder.
3. Open VLC and start a video.
4. Run `Time_stone.py` and allow webcam access.
5. Keep VLC focused and use the hand gestures to seek through the video.

The OpenCV preview window is currently disabled in the script. Stop the program with **Ctrl+C** in the terminal.

## Built with

- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) for real-time hand landmark detection
- OpenCV for webcam frame capture and image processing
- PyAutoGUI for sending playback seek keys

## Future plans

Time Stone is VLC-focused for now. Support for additional media players and more reliable gesture recognition may be added in future updates.
