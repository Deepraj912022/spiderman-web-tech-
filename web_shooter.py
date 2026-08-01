
import collections
import math
import os
import random
import sys
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp


CAPTURE_WIDTH = 640      
CAPTURE_HEIGHT = 480     
DETECT_MAX_DIM = 400     
NUM_HANDS = 1            
BLUR_DOWNSCALE = 0.5     
# Model setup
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def ensure_model() -> str:
    """Download the hand-landmark model once, next to this script, if missing."""
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    print("Downloading hand-tracking model (one-time, ~7 MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done ->", MODEL_PATH)
    except Exception as exc:  # noqa: BLE001
        print(f"Could not auto-download the model ({exc}).")
        print("Download it manually from:\n  ", MODEL_URL)
        print("and place it next to this script as 'hand_landmarker.task'.")
        sys.exit(1)
    return MODEL_PATH
# Color themes (OpenCV uses BGR)
THEMES = [
    {"name": "Classic Red & Blue", "core": (255, 255, 255), "glow": (255, 120, 40)},
    {"name": "Miles (Crimson)",    "core": (90, 90, 255),   "glow": (30, 20, 140)},
    {"name": "Toxin (Neon Green)", "core": (170, 255, 170), "glow": (40, 255, 90)},
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]
# Gesture detection -- distance-ratio based so it's robust to hand rotation
def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _extended(lm, tip: int, pip: int, wrist: int = 0) -> bool:
    return _dist(lm[wrist], lm[tip]) > _dist(lm[wrist], lm[pip]) * 1.15


def _curled(lm, tip: int, pip: int, wrist: int = 0) -> bool:
    return _dist(lm[wrist], lm[tip]) < _dist(lm[wrist], lm[pip]) * 0.95


def is_web_gesture(lm) -> bool:
    """Index (8/6) + pinky (20/18) extended, middle (12/10) + ring (16/14) curled."""
    return (
        _extended(lm, 8, 6)
        and _extended(lm, 20, 18)
        and _curled(lm, 12, 10)
        and _curled(lm, 16, 14)
    )


def ray_box_distance(origin, direction, w: int, h: int) -> float:
    """Distance from `origin` to the frame boundary along `direction`."""
    ox, oy = origin
    dx, dy = direction
    candidates = []
    if dx > 1e-6:
        candidates.append((w - 1 - ox) / dx)
    elif dx < -1e-6:
        candidates.append((0 - ox) / dx)
    if dy > 1e-6:
        candidates.append((h - 1 - oy) / dy)
    elif dy < -1e-6:
        candidates.append((0 - oy) / dy)
    candidates = [c for c in candidates if c > 0]
    return min(candidates) if candidates else 300.0
# Visual-effect classes

class WebStrand:
    """A single web strand: whips out fast, then settles into a sagging,
    Verlet-simulated rope pinned to the (moving) wrist."""

    def __init__(self, anchor, aim_dir, travel_dist, core_color, glow_color,
                 label, segments=16):
        self.anchor = np.array(anchor, dtype=np.float64)
        norm = np.linalg.norm(aim_dir)
        self.dir = aim_dir / norm if norm > 1e-6 else np.array([0.0, -1.0])
        self.travel_dist = max(float(travel_dist), 30.0)
        self.segments = segments
        self.rest_len = self.travel_dist / segments
        self.points = np.tile(self.anchor, (segments + 1, 1))
        self.prev_points = self.points.copy()
        self.shot_len = 0.0
        self.shoot_speed = self.travel_dist / 5.5   # whip-out speed
        self.state = "extending"
        self.just_landed = False
        self.life = 45
        self.max_life = 45
        self.core_color = core_color
        self.glow_color = glow_color
        self.gravity = np.array([0.0, 0.6])
        self.label = label

    def update(self, anchor):
        old_points = self.points.copy()
        self.anchor = np.array(anchor, dtype=np.float64)

        if self.state == "extending":
            self.shot_len = min(self.shot_len + self.shoot_speed, self.travel_dist)
            tip = self.anchor + self.dir * self.shot_len
            for i in range(self.segments + 1):
                d = i * self.rest_len
                self.points[i] = self.anchor + self.dir * d if d <= self.shot_len else tip
            self.points[0] = self.anchor
            self.prev_points = old_points
            if self.shot_len >= self.travel_dist:
                self.state = "settling"
                self.just_landed = True

        elif self.state == "settling":
            velocity = (self.points - self.prev_points) * 0.96
            self.prev_points = self.points.copy()
            self.points = self.points + velocity + self.gravity
            self.points[0] = self.anchor
            for _ in range(3):
                for i in range(self.segments):
                    p1, p2 = self.points[i], self.points[i + 1]
                    delta = p2 - p1
                    d = float(np.linalg.norm(delta))
                    if d < 1e-6:
                        continue
                    diff = (d - self.rest_len) / d
                    if i == 0:
                        self.points[i + 1] = p2 - delta * diff
                    else:
                        self.points[i] = p1 + delta * diff * 0.5
                        self.points[i + 1] = p2 - delta * diff * 0.5
                self.points[0] = self.anchor
            self.life -= 1
            if self.life <= 0:
                self.state = "done"

    def draw(self, glow_layer, core_layer):
        fade = self.life / self.max_life if self.state == "settling" else 1.0
        fade = max(fade, 0.15)
        core = tuple(int(c * fade) for c in self.core_color)
        glow = tuple(int(c * fade) for c in self.glow_color)
        pts = self.points.astype(np.int32)
        for i in range(self.segments):
            p1, p2 = tuple(pts[i]), tuple(pts[i + 1])
            cv2.line(glow_layer, p1, p2, glow, 7, cv2.LINE_AA)
            cv2.line(core_layer, p1, p2, core, 2, cv2.LINE_AA)


class MuzzleFlash:
    def __init__(self, pos, color, aim_dir):
        self.pos = np.array(pos, dtype=np.float64)
        self.color = color
        self.life = 8
        self.max_life = 8
        angle = math.atan2(aim_dir[1], aim_dir[0])
        self.rays = [(angle + random.uniform(-1.1, 1.1), random.uniform(10, 34))
                     for _ in range(8)]

    def update(self):
        self.life -= 1

    def draw(self, glow_layer, core_layer):
        t = self.life / self.max_life
        if t <= 0:
            return
        pos = tuple(self.pos.astype(int))
        radius = int(10 + (1 - t) * 18)
        glow_c = tuple(int(c * t) for c in self.color)
        cv2.circle(glow_layer, pos, radius + 6, glow_c, -1, cv2.LINE_AA)
        cv2.circle(core_layer, pos, max(radius // 3, 2), (255, 255, 255), -1, cv2.LINE_AA)
        for angle, length in self.rays:
            end = self.pos + np.array([math.cos(angle), math.sin(angle)]) * length * t
            cv2.line(core_layer, pos, tuple(end.astype(int)), glow_c, 2, cv2.LINE_AA)


class SplatDecal:
    def __init__(self, pos, color):
        self.pos = np.array(pos, dtype=np.float64)
        self.color = color
        self.life = 40
        self.max_life = 40
        self.rays = [(random.uniform(0, 2 * math.pi), random.uniform(10, 26))
                     for _ in range(10)]

    def update(self):
        self.life -= 1

    def draw(self, glow_layer, core_layer):
        t = self.life / self.max_life
        if t <= 0:
            return
        pos = tuple(self.pos.astype(int))
        col = tuple(int(c * t) for c in self.color)
        cv2.circle(core_layer, pos, 4, col, -1, cv2.LINE_AA)
        for angle, length in self.rays:
            end = self.pos + np.array([math.cos(angle), math.sin(angle)]) * length
            end = tuple(end.astype(int))
            cv2.line(glow_layer, pos, end, col, 3, cv2.LINE_AA)
            cv2.line(core_layer, pos, end, col, 1, cv2.LINE_AA)


class TextPop:
    def __init__(self, pos, text):
        self.pos = np.array(pos, dtype=np.float64) + np.array([-40.0, -30.0])
        self.text = text
        self.life = 30
        self.max_life = 30

    def update(self):
        self.pos[1] -= 1.2
        self.life -= 1

    def draw(self, frame):
        t = self.life / self.max_life
        if t <= 0:
            return
        overlay = frame.copy()
        cv2.putText(overlay, self.text, tuple(self.pos.astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, t, frame, 1 - t, 0, dst=frame)
# Performance helpers
def make_detect_image(rgb, max_dim):
    """Return a copy of `rgb` scaled down for hand detection. Landmarks come
    back normalized (0-1), so results still map correctly onto the full-res
    frame -- this decouples tracking cost from render/display resolution."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 0.999:
        return rgb
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(small)


def next_timestamp_ms(last_ts_ms, start_time):
    """Strictly-increasing ms timestamp, required by HandLandmarker's VIDEO
    running mode (which lets MediaPipe track the hand ROI between frames
    instead of re-running full palm detection every frame -- the single
    biggest speedup available here)."""
    ts = int((time.time() - start_time) * 1000)
    if ts <= last_ts_ms:
        ts = last_ts_ms + 1
    return ts


def composite_glow(frame, glow_layer, downscale):
    """Blur the glow layer at reduced resolution, then blend it back onto the
    full-res frame. A full-resolution Gaussian blur every frame is one of the
    most expensive steps in the whole pipeline; blurring is naturally soft
    anyway, so doing it at half-size and scaling up is visually near-identical
    and much cheaper."""
    h, w = glow_layer.shape[:2]
    small_w, small_h = max(1, int(w * downscale)), max(1, int(h * downscale))
    small = cv2.resize(glow_layer, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    small_blur = cv2.GaussianBlur(small, (0, 0), sigmaX=6, sigmaY=6)
    blurred = cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(frame, blurred)
# Drawing helpers
def draw_skeleton(frame, lm, w, h):
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 255), 1, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (x, y), 2, (0, 255, 255), -1, cv2.LINE_AA)


def draw_hud(frame, w, h, gesture_active, cooldown_frac, theme_name, fps):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)

    status = "WEB-SHOOTER READY" if gesture_active else "aim: index+pinky out, middle+ring curled"
    color = (80, 255, 120) if gesture_active else (180, 180, 180)
    cv2.putText(frame, status, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"theme: {theme_name}  |  FPS: {fps:0.0f}  |  [c] color  [k] skeleton  [m] mirror  [q] quit",
        (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1, cv2.LINE_AA,
    )

    bar_w = 160
    cv2.rectangle(frame, (14, h - 24), (14 + bar_w, h - 12), (60, 60, 60), -1)
    fill = int(bar_w * (1 - cooldown_frac))
    cv2.rectangle(frame, (14, h - 24), (14 + max(fill, 0), h - 12), color, -1)
# Main loop
def main():
    model_path = ensure_model()

    base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam (index 0). If you have multiple cameras, "
              "try changing cv2.VideoCapture(0) to 1, 2, etc.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored if unsupported by your backend

    cv2.namedWindow("Web-Shooter", cv2.WINDOW_NORMAL)

    strands, flashes, splats, pops = [], [], [], []
    cooldowns = {}
    theme_idx = 0
    show_skeleton = False
    mirror = True
    fps_hist = collections.deque(maxlen=30)
    prev_t = time.time()
    start_time = time.time()
    last_ts_ms = -1
    glow_layer = core_layer = None  # allocated once real frame size is known, then reused
    FAN_ANGLES = (-9, 0, 9)  # fires a small fanned "net" of strands, not one line

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            if glow_layer is None or glow_layer.shape[:2] != (h, w):
                glow_layer = np.zeros((h, w, 3), dtype=np.uint8)
                core_layer = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                glow_layer[:] = 0
                core_layer[:] = 0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detect_rgb = make_detect_image(rgb, DETECT_MAX_DIM)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=detect_rgb)
            last_ts_ms = next_timestamp_ms(last_ts_ms, start_time)
            result = landmarker.detect_for_video(mp_image, last_ts_ms)

            gesture_active = False
            wrist_by_label = {}
            theme = THEMES[theme_idx]

            if result.hand_landmarks:
                for hand_idx, lm in enumerate(result.hand_landmarks):
                    label = (result.handedness[hand_idx][0].category_name
                             if result.handedness else str(hand_idx))
                    wrist = (lm[0].x * w, lm[0].y * h)
                    index_tip = (lm[8].x * w, lm[8].y * h)
                    wrist_by_label[label] = wrist

                    if show_skeleton:
                        draw_skeleton(frame, lm, w, h)

                    cooldowns.setdefault(label, 0)
                    gesture = is_web_gesture(lm)
                    if gesture:
                        gesture_active = True
                        cv2.circle(frame, (int(index_tip[0]), int(index_tip[1])),
                                   8, theme["core"], 2, cv2.LINE_AA)

                    if gesture and cooldowns[label] == 0:
                        aim = np.array(index_tip) - np.array(wrist)
                        if np.linalg.norm(aim) < 1e-3:
                            aim = np.array([0.0, -1.0])
                        for ang in FAN_ANGLES:
                            rad = math.radians(ang)
                            rot = np.array([
                                aim[0] * math.cos(rad) - aim[1] * math.sin(rad),
                                aim[0] * math.sin(rad) + aim[1] * math.cos(rad),
                            ])
                            travel = min(ray_box_distance(wrist, rot, w, h), 900)
                            strands.append(WebStrand(wrist, rot, travel,
                                                      theme["core"], theme["glow"], label))
                        flashes.append(MuzzleFlash(wrist, theme["glow"], aim))
                        pops.append(TextPop(wrist, "THWIP!"))
                        cooldowns[label] = 16

                    if cooldowns[label] > 0:
                        cooldowns[label] -= 1

            for s in strands[:]:
                anchor_now = wrist_by_label.get(s.label, s.anchor)
                s.update(anchor_now)
                if s.just_landed:
                    splats.append(SplatDecal(s.points[-1], theme["glow"]))
                    s.just_landed = False
                s.draw(glow_layer, core_layer)
                if s.state == "done":
                    strands.remove(s)

            for f in flashes[:]:
                f.update()
                f.draw(glow_layer, core_layer)
                if f.life <= 0:
                    flashes.remove(f)

            for sp in splats[:]:
                sp.update()
                sp.draw(glow_layer, core_layer)
                if sp.life <= 0:
                    splats.remove(sp)

            frame = composite_glow(frame, glow_layer, BLUR_DOWNSCALE)
            frame = cv2.add(frame, core_layer)

            for p in pops[:]:
                p.update()
                p.draw(frame)
                if p.life <= 0:
                    pops.remove(p)

            now = time.time()
            dt = now - prev_t
            prev_t = now
            fps_hist.append(1.0 / dt if dt > 0 else 0.0)
            fps = sum(fps_hist) / len(fps_hist)
            cd_frac = (max(cooldowns.values()) / 16.0) if cooldowns else 0.0
            draw_hud(frame, w, h, gesture_active, cd_frac, theme["name"], fps)

            cv2.imshow("Web-Shooter", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                theme_idx = (theme_idx + 1) % len(THEMES)
            elif key == ord('k'):
                show_skeleton = not show_skeleton
            elif key == ord('m'):
                mirror = not mirror

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
