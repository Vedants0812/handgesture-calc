import cv2
import numpy as np
import time
import math

# ── Compatible mediapipe import ───────────────────────────────────────────────
try:
    from mediapipe.python.solutions.hands import Hands, HAND_CONNECTIONS
    from mediapipe.python.solutions.drawing_utils import draw_landmarks
    from mediapipe.python.solutions.drawing_styles import (
        get_default_hand_landmarks_style,
        get_default_hand_connections_style,
    )
except ImportError:
    import mediapipe as mp
    Hands            = mp.solutions.hands.Hands
    HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS
    draw_landmarks   = mp.solutions.drawing_utils.draw_landmarks
    get_default_hand_landmarks_style   = mp.solutions.drawing_styles.get_default_hand_landmarks_style
    get_default_hand_connections_style = mp.solutions.drawing_styles.get_default_hand_connections_style

# ── Gesture → digit map ───────────────────────────────────────────────────────
GESTURE_MAP = {
    (False, False, False, False, False): 0,
    (False, True,  False, False, False): 1,
    (False, True,  True,  False, False): 2,
    (False, True,  True,  True,  False): 3,
    (False, True,  True,  True,  True ): 4,
    (True,  True,  True,  True,  True ): 5,
    (True,  False, False, False, True ): 6,
    (True,  True,  False, False, True ): 7,
    (True,  True,  True,  False, False): 8,
    (True,  True,  True,  True,  False): 9,
}

# Thumbs up (confirm), thumbs down (back)
THUMBS_UP   = (True,  False, False, False, False)
THUMBS_DOWN = (True,  False, False, False, False)  # detected by direction below
BOTH_FISTS  = "RESET"

# Operation labels
OPS = {1: '+', 2: '-', 3: 'x', 4: '/'}

# States
STATE_ENTER_A  = "enter_a"
STATE_PICK_OP  = "pick_op"
STATE_ENTER_B  = "enter_b"
STATE_RESULT   = "result"
STATE_ERROR    = "error"

CONFIRM_HOLD   = 1.5   # seconds to hold thumbs-up to confirm
RESET_HOLD     = 1.8   # seconds both fists to reset

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
C_WHITE   = (245, 245, 245)
C_BLACK   = (20,  20,  20 )
C_GRAY    = (120, 120, 120)
C_TEAL    = (150, 210, 100)   # enter A
C_AMBER   = ( 60, 160, 230)   # pick op
C_BLUE    = (220, 130,  60)   # enter B
C_PURPLE  = (200,  90, 180)   # result
C_GREEN   = ( 80, 200, 100)
C_RED     = ( 60,  60, 200)
C_YELLOW  = ( 30, 210, 210)

STATE_COLORS = {
    STATE_ENTER_A : C_TEAL,
    STATE_PICK_OP : C_AMBER,
    STATE_ENTER_B : C_BLUE,
    STATE_RESULT  : C_PURPLE,
    STATE_ERROR   : C_RED,
}

# ── Helper: get finger states ─────────────────────────────────────────────────
def get_finger_states(lm, is_right: bool) -> tuple:
    if is_right:
        thumb_open = lm[4].x < lm[3].x
    else:
        thumb_open = lm[4].x > lm[3].x
    return (
        thumb_open,
        lm[8].y  < lm[6].y,
        lm[12].y < lm[10].y,
        lm[16].y < lm[14].y,
        lm[20].y < lm[18].y,
    )

def is_thumbs_up(lm, is_right: bool) -> bool:
    """Thumb up, all other fingers curled, thumb tip clearly above wrist."""
    states = get_finger_states(lm, is_right)
    if states != THUMBS_UP:
        return False
    # Thumb tip must be above wrist
    return lm[4].y < lm[0].y - 0.05

def is_fist(lm, is_right: bool) -> bool:
    states = get_finger_states(lm, is_right)
    return states == (False, False, False, False, False)

def fingers_to_digit(states: tuple) -> int:
    return GESTURE_MAP.get(states, -1)

def compute_number(left_digit: int, right_digit: int):
    """Combine left (tens) + right (units) → number 0-100."""
    if left_digit < 0 and right_digit < 0:
        return None
    if left_digit == 0 and right_digit == 0:
        return 100
    if left_digit >= 0 and right_digit >= 0:
        val = left_digit * 10 + right_digit
        return val if val > 0 else 100
    if right_digit >= 0:
        return right_digit
    return left_digit * 10

def safe_calc(a, op, b):
    try:
        if op == '+': return a + b, None
        if op == '-': return a - b, None
        if op == 'x': return a * b, None
        if op == '/':
            if b == 0:
                return None, "Div by zero!"
            result = a / b
            # Show as integer if clean
            if result == int(result):
                return int(result), None
            return round(result, 4), None
    except Exception as e:
        return None, str(e)
    return None, "Unknown op"

# ── Drawing helpers ───────────────────────────────────────────────────────────
def alpha_rect(img, pt1, pt2, color, alpha=0.75, radius=12):
    x1, y1 = pt1; x2, y2 = pt2
    ov = img.copy()
    # Rounded rect via 4 circles + 2 rects
    cv2.rectangle(ov, (x1+radius, y1), (x2-radius, y2), color, -1)
    cv2.rectangle(ov, (x1, y1+radius), (x2, y2-radius), color, -1)
    for cx, cy in [(x1+radius,y1+radius),(x2-radius,y1+radius),
                   (x1+radius,y2-radius),(x2-radius,y2-radius)]:
        cv2.circle(ov, (cx,cy), radius, color, -1)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)

def progress_arc(img, center, radius, progress, color, thickness=5):
    """Draw a circular progress arc (0.0 to 1.0)."""
    angle = int(360 * progress)
    cv2.ellipse(img, center, (radius, radius), -90, 0, angle, color, thickness, cv2.LINE_AA)

def put_text_centered(img, text, cx, cy, scale, color, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(img, text, (cx - tw//2, cy + th//2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def draw_step_bar(frame, state):
    """Top step indicator showing current state."""
    h, w = frame.shape[:2]
    steps = [
        (STATE_ENTER_A,  "1  Enter A",  C_TEAL),
        (STATE_PICK_OP,  "2  Operator", C_AMBER),
        (STATE_ENTER_B,  "3  Enter B",  C_BLUE),
        (STATE_RESULT,   "4  Result",   C_PURPLE),
    ]
    # dark bar
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (w, 58), C_BLACK, -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)

    seg_w = w // len(steps)
    for i, (st, label, col) in enumerate(steps):
        x = i * seg_w
        active = (st == state) or (state == STATE_ERROR and st == STATE_RESULT)
        if active:
            alpha_rect(frame, (x+4, 6), (x+seg_w-4, 52), col, alpha=0.4, radius=8)
            cv2.putText(frame, label, (x+14, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, label, (x+14, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_GRAY, 1, cv2.LINE_AA)
        # divider
        if i > 0:
            cv2.line(frame, (x, 8), (x, 50), C_GRAY, 1)

def draw_expression(frame, num_a, op, num_b, result, state, error_msg):
    """Equation bar at bottom."""
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, h-80), (w, h), C_BLACK, -1)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)

    parts = []
    col_a  = C_TEAL   if state in (STATE_ENTER_A,)             else C_WHITE
    col_op = C_AMBER  if state in (STATE_PICK_OP,)             else C_WHITE
    col_b  = C_BLUE   if state in (STATE_ENTER_B,)             else C_WHITE
    col_r  = C_GREEN  if result is not None else (C_RED if error_msg else C_GRAY)

    a_str  = str(num_a) if num_a is not None else "  ?"
    op_str = op if op else "  ?"
    b_str  = str(num_b) if num_b is not None else "  ?"
    eq_str = "="
    r_str  = (error_msg or str(result)) if (result is not None or error_msg) else "  ?"

    line = f"{a_str}  {op_str}  {b_str}  {eq_str}  {r_str}"
    # Draw each segment with its own colour
    cursor_x = 20
    base_y   = h - 22
    scale    = 1.2

    def draw_part(txt, col):
        nonlocal cursor_x
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(frame, txt, (cursor_x, base_y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
        cursor_x += tw + 12

    draw_part(a_str,  col_a)
    draw_part(op_str, col_op)
    draw_part(b_str,  col_b)
    draw_part("=",    C_WHITE)
    draw_part(r_str,  col_r)

def draw_main_panel(frame, state, current_number, op, confirm_progress,
                    reset_progress, left_digit, right_digit):
    """Central info panel."""
    h, w = frame.shape[:2]
    pw, ph = 320, 200
    px = (w - pw) // 2
    py = 75

    state_col = STATE_COLORS.get(state, C_GRAY)
    alpha_rect(frame, (px, py), (px+pw, py+ph), (30,30,30), alpha=0.72, radius=16)
    cv2.rectangle(frame, (px, py), (px+pw, py+ph), state_col, 1, cv2.LINE_AA)

    # State label
    state_labels = {
        STATE_ENTER_A: "Show number A",
        STATE_PICK_OP: "Pick operator",
        STATE_ENTER_B: "Show number B",
        STATE_RESULT:  "Result!",
        STATE_ERROR:   "Error",
    }
    cv2.putText(frame, state_labels.get(state,""), (px+14, py+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_col, 2, cv2.LINE_AA)

    # Big number / op display
    if state == STATE_PICK_OP:
        op_hint = "1=+   2=-   3=x   4=/"
        put_text_centered(frame, op_hint, px+pw//2, py+80, 0.7, C_AMBER, 2)
        if right_digit in OPS:
            put_text_centered(frame, OPS[right_digit], px+pw//2, py+145, 3.5, C_AMBER, 4)
    else:
        disp = str(current_number) if current_number is not None else "---"
        fs   = 3.5 if (current_number is None or current_number < 100) else 2.8
        put_text_centered(frame, disp, px+pw//2, py+130, fs, C_WHITE, 4)

    # Hand digit hints (small, bottom of panel)
    if state in (STATE_ENTER_A, STATE_ENTER_B):
        ld = str(left_digit)  if left_digit  >= 0 else "?"
        rd = str(right_digit) if right_digit >= 0 else "?"
        hint = f"Left(tens):{ld}   Right(units):{rd}"
        put_text_centered(frame, hint, px+pw//2, py+ph-14, 0.45, C_GRAY, 1)

    # Confirm arc (top-right of panel)
    if confirm_progress > 0:
        arc_c = (px+pw-28, py+28)
        cv2.circle(frame, arc_c, 20, C_GRAY, 2, cv2.LINE_AA)
        progress_arc(frame, arc_c, 20, confirm_progress, C_GREEN, 4)
        cv2.putText(frame, "OK", (arc_c[0]-10, arc_c[1]+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GREEN, 1, cv2.LINE_AA)

    # Reset arc (bottom-left of panel)
    if reset_progress > 0:
        arc_c2 = (px+28, py+ph-28)
        cv2.circle(frame, arc_c2, 18, C_GRAY, 2, cv2.LINE_AA)
        progress_arc(frame, arc_c2, 18, reset_progress, C_RED, 3)
        cv2.putText(frame, "RST", (arc_c2[0]-14, arc_c2[1]+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, C_RED, 1, cv2.LINE_AA)

def draw_hint_bar(frame):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, h-22), (w, h), C_BLACK, -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame,
                "Hold THUMBS-UP 1.5s to confirm  |  Both FISTS to reset  |  Q to quit",
                (12, h-5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1, cv2.LINE_AA)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n=== Hand Gesture Calculator ===")
    print("Controls:")
    print("  Show number: Left hand = tens digit, Right hand = units digit")
    print("  Confirm:     Hold THUMBS-UP for 1.5 seconds")
    print("  Pick op:     Right hand - 1 finger=+  2=-  3=x  4=/")
    print("  Reset:       Both fists for 1.8 seconds")
    print("  Quit:        Q\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # --- Calculator state ---
    state      = STATE_ENTER_A
    num_a      = None
    num_b      = None
    op         = None
    result     = None
    error_msg  = None

    # Confirm / reset tracking
    confirm_start  = None   # when thumbs-up began
    reset_start    = None   # when both-fists began

    prev_time = time.time()

    with Hands(model_complexity=1, max_num_hands=2,
               min_detection_confidence=0.70,
               min_tracking_confidence=0.55) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res   = hands.process(rgb)
            rgb.flags.writeable = True

            left_digit  = -1
            right_digit = -1
            left_lm     = None
            right_lm    = None

            thumbs_up_seen  = False
            both_fists_seen = False

            if res.multi_hand_landmarks:
                for hlm, hinfo in zip(res.multi_hand_landmarks, res.multi_handedness):
                    label    = hinfo.classification[0].label
                    is_right = (label == "Right")
                    lm       = hlm.landmark

                    draw_landmarks(frame, hlm, HAND_CONNECTIONS,
                                   get_default_hand_landmarks_style(),
                                   get_default_hand_connections_style())

                    states = get_finger_states(lm, is_right)
                    digit  = fingers_to_digit(states)

                    if label == "Left":
                        left_digit = digit
                        left_lm    = lm
                    else:
                        right_digit = digit
                        right_lm    = lm

                # Thumbs-up detection (either hand)
                for hlm, hinfo in zip(res.multi_hand_landmarks, res.multi_handedness):
                    is_right = (hinfo.classification[0].label == "Right")
                    if is_thumbs_up(hlm.landmark, is_right):
                        thumbs_up_seen = True

                # Both-fists reset
                if (left_digit == 0 and right_digit == 0 and
                        left_lm is not None and right_lm is not None):
                    both_fists_seen = True

            # ── Confirm timer ─────────────────────────────────────────────
            now = time.time()
            confirm_progress = 0.0
            reset_progress   = 0.0

            if thumbs_up_seen and state != STATE_RESULT:
                if confirm_start is None:
                    confirm_start = now
                elapsed = now - confirm_start
                confirm_progress = min(elapsed / CONFIRM_HOLD, 1.0)
                if elapsed >= CONFIRM_HOLD:
                    # --- Transition ---
                    if state == STATE_ENTER_A:
                        candidate = compute_number(left_digit, right_digit)
                        if candidate is not None:
                            num_a = candidate
                            state = STATE_PICK_OP
                    elif state == STATE_PICK_OP:
                        if right_digit in OPS:
                            op    = OPS[right_digit]
                            state = STATE_ENTER_B
                    elif state == STATE_ENTER_B:
                        candidate = compute_number(left_digit, right_digit)
                        if candidate is not None:
                            num_b  = candidate
                            result, error_msg = safe_calc(num_a, op, num_b)
                            state  = STATE_RESULT
                    confirm_start = None
            else:
                confirm_start = None

            # ── Reset timer ───────────────────────────────────────────────
            if both_fists_seen:
                if reset_start is None:
                    reset_start = now
                elapsed = now - reset_start
                reset_progress = min(elapsed / RESET_HOLD, 1.0)
                if elapsed >= RESET_HOLD:
                    state      = STATE_ENTER_A
                    num_a = num_b = op = result = error_msg = None
                    reset_start = None
            else:
                reset_start = None

            # ── Current number for display ────────────────────────────────
            if state == STATE_ENTER_A:
                current_number = compute_number(left_digit, right_digit)
            elif state == STATE_PICK_OP:
                current_number = None
            elif state == STATE_ENTER_B:
                current_number = compute_number(left_digit, right_digit)
            elif state == STATE_RESULT:
                current_number = result

            # ── Draw UI ───────────────────────────────────────────────────
            draw_step_bar(frame, state)
            draw_main_panel(frame, state, current_number, op,
                            confirm_progress, reset_progress,
                            left_digit, right_digit)
            draw_expression(frame, num_a, op, num_b, result, state, error_msg)
            draw_hint_bar(frame)

            # FPS
            fps      = 1.0 / max(now - prev_time, 1e-9)
            prev_time = now
            cv2.putText(frame, f"FPS {fps:.0f}", (10, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_GRAY, 1)

            cv2.imshow("Hand Gesture Calculator", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
