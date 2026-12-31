import math
import cv2
import time
import mediapipe as mp
import threading
import os
import pyautogui as p

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
Device = 0

HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

latest_result = None
result_lock = threading.Lock()


def result_callback(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    """
    :param result:
    :param timestamp_ms:
    :type output_image: object
    """
    global latest_result
    with result_lock:
        latest_result = result


def draw_landmarks_on_image(bgr_image, detection_result):
    """Draws hand landmarks + handedness label directly with OpenCV (no mp.solutions needed)."""
    annotated_image = bgr_image.copy()
    height, width, _ = annotated_image.shape

    WRIST_normalised = detection_result.hand_landmarks[0][0]
    THUMB_TIP_normalised = detection_result.hand_landmarks[0][4]
    PINKY_TIP_normalised = detection_result.hand_landmarks[0][20]

    WRIST = [int(WRIST_normalised.x * width), int(WRIST_normalised.y * height)]
    THUMB_TIP = [int(THUMB_TIP_normalised.x * width), int(THUMB_TIP_normalised.y * height)]
    PINKY_TIP = [int(PINKY_TIP_normalised.x * width), int(PINKY_TIP_normalised.y * height)]

    cv2.line(annotated_image, THUMB_TIP, (THUMB_TIP[0], WRIST[1]), (0, 255, 0), 2)
    cv2.line(annotated_image, PINKY_TIP, (PINKY_TIP[0], WRIST[1]), (0, 255, 0), 2)

    x2, x1, y2, y1 = THUMB_TIP[0], THUMB_TIP[0], WRIST[1], THUMB_TIP[1]

    THUMB_TIP_to_WRIST = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    x2, x1, y2, y1 = PINKY_TIP[0], PINKY_TIP[0], WRIST[1], PINKY_TIP[1]

    PINKY_TIP_to_WRIST = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    TEXT_COO = (10, 40)

    if THUMB_TIP_to_WRIST < PINKY_TIP_to_WRIST and (THUMB_TIP_to_WRIST < 75):
        cv2.putText(annotated_image, "PAST: ", TEXT_COO, cv2.FONT_HERSHEY_SIMPLEX, 2, (120, 255, 100), 2, cv2.LINE_AA)
        p.press("left", presses=1)
    elif THUMB_TIP_to_WRIST > PINKY_TIP_to_WRIST and (PINKY_TIP_to_WRIST < 100):
        cv2.putText(annotated_image, "FUTURE: ", TEXT_COO, cv2.FONT_HERSHEY_SIMPLEX, 2, (120, 255, 100), 2, cv2.LINE_AA)
        p.press("right", presses=1)
    else:
        cv2.putText(annotated_image, "EQUAL(Turn-More)", TEXT_COO, cv2.FONT_HERSHEY_SIMPLEX, 2, (120, 255, 100), 2,
                    cv2.LINE_AA)
    return annotated_image


def main():
    model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

    base_options = BaseOptions(model_asset_path=model_path)
    options = HandLandmarkerOptions(
        base_options=base_options,
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=result_callback,
    )

    detector = HandLandmarker.create_from_options(options)

    cam = cv2.VideoCapture(Device)
    start_time = time.time()

    try:
        while cam.isOpened():
            ret, frame = cam.read()
            if not ret:
                print("Failed to grab frame from camera")
                break

            frame = cv2.resize(frame, (1280, 720))

            # MediaPipe expects RGB, OpenCV gives BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Monotonically increasing timestamp relative to start (safer than raw epoch ms)
            timestamp_ms = int((time.time() - start_time) * 1000)
            detector.detect_async(mp_image, timestamp_ms)

            with result_lock:
                result = latest_result

            if result is not None and len(result.hand_landmarks) > 0:
                display_frame = draw_landmarks_on_image(frame, result)
            else:
                display_frame = frame  # always show something, even with no hand

            # This line shows output frame, but not required:-
            # cv2.imshow("Hand Landmarker", display_frame)

            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()
