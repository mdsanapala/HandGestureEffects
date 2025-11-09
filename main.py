import cv2
import time
import numpy as np
import mediapipe as mp

# --- MediaPipe setup ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# --- Finger index constants (MediaPipe landmark indices) ---
TIP_IDS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky
PIP_IDS = [3, 6, 10, 14, 18]   # thumb IP, and PIP joints for others

def count_fingers(hand_landmarks, handedness_label, image_w, image_h):
    """
    Returns number of raised fingers (0-5).
    For index..pinky: tip.y < pip.y means 'up' (since y increases downward in image coordinates).
    For thumb: depends on handedness (left/right) comparing x positions.
    """
    lm = hand_landmarks.landmark

    def to_pixel(idx):
        return int(lm[idx].x * image_w), int(lm[idx].y * image_h)

    fingers_up = 0

    # Thumb logic:
    # For Right hand: thumb is on the left side of the hand (in the image), so tip.x < ip.x means 'up'
    # For Left hand: tip.x > ip.x means 'up'
    thumb_tip_x, thumb_tip_y = to_pixel(TIP_IDS[0])
    thumb_ip_x, thumb_ip_y = to_pixel(PIP_IDS[0])
    if handedness_label == "Right":
        if thumb_tip_x < thumb_ip_x - 5:
            fingers_up += 1
    else:  # Left
        if thumb_tip_x > thumb_ip_x + 5:
            fingers_up += 1

    # Other four fingers
    for tip_id, pip_id in zip(TIP_IDS[1:], PIP_IDS[1:]):
        tip_x, tip_y = to_pixel(tip_id)
        pip_x, pip_y = to_pixel(pip_id)
        if tip_y < pip_y - 5:
            fingers_up += 1

    return fingers_up

def pixelate(img, blocks=16):
    h, w = img.shape[:2]
    block_h = max(1, h // blocks)
    block_w = max(1, w // blocks)
    temp = cv2.resize(img, (block_w, block_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

def apply_effect(frame, count, hue_shift):
    """
    Applies an effect based on number of raised fingers.
    Returns (processed_frame, effect_name).
    """
    if count == 0:
        return frame, "None"
    elif count == 1:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "Grayscale"
    elif count == 2:
        blurred = cv2.GaussianBlur(frame, (21, 21), 0)
        return blurred, "Gaussian Blur"
    elif count == 3:
        edges = cv2.Canny(frame, 80, 160)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), "Canny Edges"
    elif count == 4:
        return pixelate(frame, blocks=20), "Pixelate"
    else:
        # 5 fingers: color cycle + mirror + light trail
        flipped = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(flipped, cv2.COLOR_BGR2HSV).astype(np.uint16)
        hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180  # hue channel [0,180)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        colored = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return colored, "Psychedelic Mirror"

def overlay_text(img, text, pos=(10, 30)):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # use 1 or 2 if you have multiple cameras
    if not cap.isOpened():
        print("ERROR: Could not access the webcam. Try a different index (0/1/2) or close other apps using the camera.")
        return

    # Trail buffer for 5-finger effect
    trail = None
    alpha_trail = 0.85  # higher = longer trail

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    ) as hands:
        prev_time = time.time()
        hue_shift = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARNING: Failed to read frame from camera.")
                break

            # Keep a copy for drawing
            display = frame.copy()

            # Process with MediaPipe (expects RGB)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            h, w = frame.shape[:2]
            fingers = 0
            handed_label = "Right"

            if result.multi_hand_landmarks and result.multi_handedness:
                hand_landmarks = result.multi_hand_landmarks[0]
                handed_label = result.multi_handedness[0].classification[0].label  # "Left" or "Right"

                # Draw landmarks
                mp_draw.draw_landmarks(
                    display,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

                fingers = count_fingers(hand_landmarks, handed_label, w, h)

            # Apply effect based on finger count
            hue_shift = (hue_shift + 2) % 180
            effected, effect_name = apply_effect(display, fingers, hue_shift)

            # Add light trail only for 5 fingers
            if fingers == 5:
                if trail is None:
                    trail = effected.copy().astype(np.float32)
                else:
                    cv2.accumulateWeighted(effected, trail, 1 - alpha_trail)
                blended = cv2.addWeighted(effected, 0.7, trail.astype(np.uint8), 0.3, 0)
                out = blended
            else:
                trail = None
                out = effected

            # FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if curr_time != prev_time else 0.0
            prev_time = curr_time

            # Overlays
            overlay_text(out, f"Fingers: {fingers} ({handed_label})", (10, 30))
            overlay_text(out, f"Effect: {effect_name}", (10, 60))
            overlay_text(out, f"FPS: {fps:.1f}", (10, 90))
            overlay_text(out, "Keys: Q=Quit, S=Save Frame", (10, h - 20))

            cv2.imshow("Hand Gesture Effects", out)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                ts = int(time.time())
                cv2.imwrite(f"frame_{ts}.png", out)
                print(f"Saved frame_{ts}.png")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
