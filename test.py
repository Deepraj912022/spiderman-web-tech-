"""Synthetic test harness for web_shooter.py -- no camera / no model download needed."""
import math
import time
import numpy as np
import cv2

import web_shooter as ws

W, H = 640, 480


class FakeLandmark:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def make_gesture_landmarks(open_gesture=True):
    """Build a fake 21-point hand roughly centered, in the web-shooting pose."""
    lm = [FakeLandmark(0.5, 0.5) for _ in range(21)]
    lm[0] = FakeLandmark(0.5, 0.6)   # wrist
    lm[9] = FakeLandmark(0.5, 0.5)   # middle mcp
    if open_gesture:
        lm[6] = FakeLandmark(0.5, 0.45)   # index pip
        lm[8] = FakeLandmark(0.5, 0.30)   # index tip (far from wrist -> extended)
        lm[18] = FakeLandmark(0.6, 0.45)  # pinky pip
        lm[20] = FakeLandmark(0.62, 0.30) # pinky tip (extended)
        lm[10] = FakeLandmark(0.5, 0.48)  # middle pip
        lm[12] = FakeLandmark(0.5, 0.55)  # middle tip (close to wrist -> curled)
        lm[14] = FakeLandmark(0.55, 0.48) # ring pip
        lm[16] = FakeLandmark(0.55, 0.55) # ring tip (curled)
    else:
        for i in [6, 8, 10, 12, 14, 16, 18, 20]:
            lm[i] = FakeLandmark(0.5, 0.55)  # all bunched near wrist -> not a gesture
    return lm


def test_gesture_detection():
    open_lm = make_gesture_landmarks(True)
    closed_lm = make_gesture_landmarks(False)
    assert ws.is_web_gesture(open_lm) is True, "Expected gesture pose to be detected"
    assert ws.is_web_gesture(closed_lm) is False, "Expected non-gesture pose to be rejected"
    print("[OK] gesture detection (rotation-robust distance ratios)")


def test_ray_box_distance():
    d = ws.ray_box_distance((100, 100), np.array([1.0, 0.0]), W, H)
    assert abs(d - (W - 1 - 100)) < 1e-6, d
    d2 = ws.ray_box_distance((320, 240), np.array([0.0, -1.0]), W, H)
    assert abs(d2 - 240) < 1e-6, d2
    print("[OK] ray_box_distance edge intersection math")


def test_web_strand_lifecycle():
    anchor = (100.0, 400.0)
    aim = np.array([0.3, -1.0])
    travel = ws.ray_box_distance(anchor, aim, W, H)
    strand = ws.WebStrand(anchor, aim, travel, (255, 255, 255), (255, 120, 40), label="Right")

    assert strand.state == "extending"
    steps_extending = 0
    for _ in range(200):
        strand.update(anchor)
        steps_extending += 1
        assert np.isfinite(strand.points).all(), "NaN/inf in strand points"
        if strand.state != "extending":
            break
    assert strand.state == "settling", f"Should reach settling, got {strand.state} after {steps_extending} steps"
    assert strand.just_landed is True

    steps_settling = 0
    for _ in range(200):
        strand.update(anchor)
        steps_settling += 1
        assert np.isfinite(strand.points).all(), "NaN/inf during settling"
        if strand.state == "done":
            break
    assert strand.state == "done", f"Strand never finished settling after {steps_settling} steps"
    print(f"[OK] WebStrand lifecycle: extending={steps_extending} frames, settling={steps_settling} frames")


def test_web_strand_moving_anchor_tracks_hand():
    anchor0 = (50.0, 50.0)
    aim = np.array([1.0, 0.0])
    strand = ws.WebStrand(anchor0, aim, 300, (255, 255, 255), (255, 120, 40), label="Left")
    # Move the hand every frame during extension -- points[0] must always equal current anchor
    for i in range(5):
        anchor_i = (50.0 + i * 10, 50.0 + i * 2)
        strand.update(anchor_i)
        assert tuple(strand.points[0]) == anchor_i, "Strand base should follow moving wrist"
    print("[OK] WebStrand base stays pinned to a moving hand")


def test_draw_calls_do_not_crash():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    glow = np.zeros_like(frame)
    core = np.zeros_like(frame)

    anchor = (300.0, 300.0)
    aim = np.array([0.0, -1.0])
    strand = ws.WebStrand(anchor, aim, 200, (255, 255, 255), (255, 120, 40), label="Right")
    for _ in range(60):
        strand.update(anchor)
    strand.draw(glow, core)

    flash = ws.MuzzleFlash(anchor, (255, 120, 40), aim)
    for _ in range(4):
        flash.update()
        flash.draw(glow, core)

    splat = ws.SplatDecal(anchor, (255, 120, 40))
    for _ in range(10):
        splat.update()
        splat.draw(glow, core)

    pop = ws.TextPop(anchor, "THWIP!")
    for _ in range(10):
        pop.update()
        pop.draw(frame)

    blurred = cv2.GaussianBlur(glow, (0, 0), sigmaX=9, sigmaY=9)
    frame = cv2.add(frame, blurred)
    frame = cv2.add(frame, core)
    assert frame.shape == (H, W, 3)
    assert frame.dtype == np.uint8
    print("[OK] all draw() calls run against real OpenCV buffers without crashing")


def test_make_detect_image_downscales_and_preserves_normalization():
    big = np.zeros((480, 640, 3), dtype=np.uint8)
    small = ws.make_detect_image(big, max_dim=400)
    assert max(small.shape[:2]) <= 400
    assert small.shape[2] == 3
    # a landmark at normalized (0.5, 0.5) still means "center of frame"
    # regardless of what size we ran detection at -- nothing to compute here,
    # just confirming resize keeps the same aspect ratio (no distortion)
    orig_ratio = big.shape[1] / big.shape[0]
    new_ratio = small.shape[1] / small.shape[0]
    assert abs(orig_ratio - new_ratio) < 0.01

    # already-small images should pass through unchanged (no wasted resize)
    tiny = np.zeros((200, 300, 3), dtype=np.uint8)
    same = ws.make_detect_image(tiny, max_dim=400)
    assert same.shape == tiny.shape
    print("[OK] make_detect_image downscales large frames, passes through small ones")


def test_timestamps_strictly_increase():
    start = time.time() - 0.0005  # pretend we started slightly in the past
    last = -1
    for _ in range(50):
        ts = ws.next_timestamp_ms(last, start)
        assert ts > last, "VIDEO mode requires strictly increasing timestamps"
        last = ts
    print("[OK] next_timestamp_ms always increases, even on back-to-back fast calls")


def test_composite_glow_cheap_blur():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    glow = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.line(glow, (100, 100), (300, 300), (255, 120, 40), 7, cv2.LINE_AA)
    out = ws.composite_glow(frame, glow, downscale=0.5)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert out.sum() > 0, "expected some glow to be visible after compositing"
    print("[OK] composite_glow (downscaled blur) runs and produces visible output")


def test_hud_and_skeleton():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    ws.draw_hud(frame, W, H, gesture_active=True, cooldown_frac=0.4,
                theme_name=ws.THEMES[0]["name"], fps=27.3)
    lm = make_gesture_landmarks(True)
    ws.draw_skeleton(frame, lm, W, H)
    print("[OK] draw_hud / draw_skeleton run without error")


def test_full_frame_simulation():
    """Simulate ~150 frames of the main-loop body (sans camera/model) with a
    hand that appears, holds the gesture, moves, then disappears -- to shake
    out any interaction bugs between strands/flashes/splats/cooldowns."""
    strands, flashes, splats, pops = [], [], [], []
    cooldowns = {}
    theme = ws.THEMES[0]
    FAN_ANGLES = (-9, 0, 9)

    frame_no = 0
    max_frames = 400  # safety cap so a real bug (stuck object) fails fast instead of hanging
    while frame_no < max_frames:
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        glow_layer = np.zeros_like(frame)
        core_layer = np.zeros_like(frame)
        wrist_by_label = {}

        hand_present = frame_no < 90
        if hand_present:
            label = "Right"
            wrist = (200.0 + frame_no, 400.0 - frame_no * 0.5)
            index_tip = (wrist[0], wrist[1] - 150)
            wrist_by_label[label] = wrist
            cooldowns.setdefault(label, 0)
            gesture = True  # hold the pose the whole time
            if gesture and cooldowns[label] == 0:
                aim = np.array(index_tip) - np.array(wrist)
                for ang in FAN_ANGLES:
                    rad = math.radians(ang)
                    rot = np.array([
                        aim[0] * math.cos(rad) - aim[1] * math.sin(rad),
                        aim[0] * math.sin(rad) + aim[1] * math.cos(rad),
                    ])
                    travel = min(ws.ray_box_distance(wrist, rot, W, H), 900)
                    strands.append(ws.WebStrand(wrist, rot, travel,
                                                 theme["core"], theme["glow"], label))
                flashes.append(ws.MuzzleFlash(wrist, theme["glow"], aim))
                pops.append(ws.TextPop(wrist, "THWIP!"))
                cooldowns[label] = 16
            if cooldowns[label] > 0:
                cooldowns[label] -= 1

        for s in strands[:]:
            anchor_now = wrist_by_label.get(s.label, s.anchor)
            s.update(anchor_now)
            assert np.isfinite(s.points).all()
            if s.just_landed:
                splats.append(ws.SplatDecal(s.points[-1], theme["glow"]))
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

        blurred = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=9, sigmaY=9)
        frame = cv2.add(frame, blurred)
        frame = cv2.add(frame, core_layer)

        for p in pops[:]:
            p.update()
            p.draw(frame)
            if p.life <= 0:
                pops.remove(p)

        assert frame.dtype == np.uint8 and frame.shape == (H, W, 3)

        frame_no += 1
        if not hand_present and not strands and not flashes and not splats and not pops:
            break  # everything drained naturally

    # After the hand leaves and everything has had time to fade, all effect
    # lists should have drained back to empty (no leaks / stuck objects),
    # and this should happen comfortably before the safety cap.
    assert strands == [] and flashes == [] and splats == [] and pops == [], (
        len(strands), len(flashes), len(splats), len(pops)
    )
    assert frame_no < max_frames, "effects never drained -- possible stuck-object bug"
    print(f"[OK] full simulation over {frame_no} frames: spawns, animates, and cleans up correctly")


if __name__ == "__main__":
    test_gesture_detection()
    test_ray_box_distance()
    test_web_strand_lifecycle()
    test_web_strand_moving_anchor_tracks_hand()
    test_draw_calls_do_not_crash()
    test_make_detect_image_downscales_and_preserves_normalization()
    test_timestamps_strictly_increase()
    test_composite_glow_cheap_blur()
    test_hud_and_skeleton()
    test_full_frame_simulation()
    print("\nALL TESTS PASSED")
