"""Put the character into the dancer's own video: a transparent render (render_system(transparent=True)) stood on the
floor next to the dancer, a little further back, so the dancer's body (MediaPipe person mask) passes in front of it."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from dancebuddy.agent.tools.perception.video import _ensure_model, _readable_video, load_keypoints

NOSE, L_HIP, R_HIP = 0, 23, 24
FEET = [27, 28, 29, 30, 31, 32]


def _alpha_box(a: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(a > 8)
    if len(ys) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _dancer(kp: dict, w: int, h: int) -> dict:
    img = kp["image"]
    feet_y = img[:, FEET, 1].max(1) * h
    body_h = float(np.median(feet_y - img[:, NOSE, 1] * h)) * 1.12  # nose to feet, plus the top of the head
    legs = img[:, 23:33, 0] * w
    return {"ground": float(np.percentile(feet_y, 85)), "height": body_h,
            "horizon": float(np.median(img[:, [L_HIP, R_HIP], 1].mean(1))) * h,  # phone held about hip high
            "left": float(np.percentile(legs.min(1), 5)), "right": float(np.percentile(legs.max(1), 95))}


class _PersonMask:
    def __init__(self, fps: float):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp, self.fps, self.i = mp, fps, 0
        self.lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_ensure_model())),
            running_mode=vision.RunningMode.VIDEO, num_poses=1, output_segmentation_masks=True))

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb),
                                       int(self.i * 1000 / self.fps))
        self.i += 1
        if not res.segmentation_masks:
            return np.zeros(frame.shape[:2], np.float32)
        m = res.segmentation_masks[0].numpy_view().astype(np.float32)
        m = m[:, :, 0] if m.ndim == 3 else m
        return cv2.GaussianBlur(np.clip((m - 0.3) / 0.4, 0, 1), (0, 0), 1.5)


def overlay(run_dir: Path, system: str, preview: bool = False, scale: float = 0.3, depth: float = 1.12,
            side: str = "auto", tuck: float = 0.25, shadow: bool = True) -> Path:
    """The dancer's video with the character standing beside them. scale: its height as a fraction of the dancer's
    if it stood level with them; depth: 1 = level with the dancer, more = in front (bigger, lower), less = further back (smaller, behind the
    dancer); side: 'left', 'right' or the one with more room; tuck: how much of it may be behind the dancer's legs.
    Writes <run>/overlay_<system>[_preview].mp4 with the clip's sound."""
    from dancebuddy.agent.tools.render import frames_dir
    run_dir = Path(run_dir)
    fr = run_dir / system / frames_dir(preview, transparent=True)
    files = sorted(fr.glob("frame_*.png"))
    if not files:
        raise SystemExit(f"no transparent frames in {fr}: render with transparent=True first")
    info = json.loads((fr / "render_info.json").read_text())
    score = json.loads((run_dir / "dance_score.json").read_text())
    src = (run_dir / "source.txt").read_text().strip() if (run_dir / "source.txt").exists() else score["source"]
    readable = _readable_video(Path(src), run_dir)

    cap = cv2.VideoCapture(str(readable))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    d = _dancer(load_keypoints(run_dir / "keypoints.npz"), W, H)

    # the character's size and floor line in its own render, from a sample of frames
    boxes = [b for f in files[:: max(1, len(files) // 40)]
             if (b := _alpha_box(cv2.imread(str(f), cv2.IMREAD_UNCHANGED)[:, :, 3])) is not None]
    if not boxes:
        raise SystemExit(f"{fr} frames are empty")
    bx = np.array(boxes)
    char_h = float(np.median(bx[:, 3] - bx[:, 1]))
    char_w = float(np.median(bx[:, 2] - bx[:, 0]))
    floor_row = float(np.percentile(bx[:, 3], 90))
    centre_col = float(np.median((bx[:, 0] + bx[:, 2]) / 2))

    ground = d["horizon"] + (d["ground"] - d["horizon"]) * depth
    ground = min(ground, H - 0.01 * H)  # in front of the dancer, the floor runs out at the bottom of the picture
    if depth > 1:
        tuck = 0.0  # in front, it would cover the dancer's leg
    k = scale * depth * d["height"] / char_h
    out_w = char_w * k
    room = {"left": d["left"], "right": W - d["right"]}
    if side == "auto":
        side = max(room, key=room.get)
    sign = -1 if side == "left" else 1
    edge = d["left"] if sign < 0 else d["right"]
    cx = edge + sign * out_w * (0.5 - tuck)
    cx = float(np.clip(cx, out_w / 2, W - out_w / 2))
    behind = depth < 0.98  # the dancer is nearer the camera, so they cover it

    n = min(len(files), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * info["fps"] / vfps))
    out = run_dir / f"overlay_{system}{'_preview' if preview else ''}.mp4"
    out_fps = info["fps"]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", f"{out_fps:g}", "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-shortest", str(out)], stdin=subprocess.PIPE)
    person = _PersonMask(vfps) if behind else None

    vid_i, frame, mask = -1, None, None
    for i in range(n):
        want = int(round(i * vfps / out_fps))
        while vid_i < want:
            ok, f = cap.read()
            if not ok:
                break
            frame, vid_i = f, vid_i + 1
            if person:
                mask = person(frame)
        if frame is None:
            break
        orig = frame.astype(np.float32)
        comp = orig.copy()
        rgba = cv2.imread(str(files[i]), cv2.IMREAD_UNCHANGED)
        rh, rw = rgba.shape[:2]
        sw, sh = max(1, int(rw * k)), max(1, int(rh * k))
        small = cv2.resize(rgba, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        x0 = int(round(cx - centre_col * k))
        y0 = int(round(ground - floor_row * k))  # its floor line on the floor

        if shadow:
            b = _alpha_box(rgba[:, :, 3])
            lift = max(0.0, floor_row - b[3]) if b else 0.0  # higher hop, smaller and fainter shadow
            fade = float(np.clip(1 - lift / (0.5 * char_h), 0.3, 1))
            layer = np.zeros((H, W), np.float32)
            cv2.ellipse(layer, (int(cx), int(ground)), (int(out_w * 0.4 * fade), int(out_w * 0.08 * fade)),
                        0, 0, 360, 1.0, -1)
            layer = cv2.GaussianBlur(layer, (0, 0), max(2.0, out_w * 0.04)) * 0.45 * fade
            comp *= (1 - layer)[:, :, None]

        ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
        if ax1 > ax0 and ay1 > ay0:
            patch = small[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
            a = patch[:, :, 3:4] / 255.0
            comp[ay0:ay1, ax0:ax1] = patch[:, :, :3] * a + comp[ay0:ay1, ax0:ax1] * (1 - a)
        if mask is not None:
            comp = orig * mask[:, :, None] + comp * (1 - mask[:, :, None])
        ff.stdin.write(np.clip(comp, 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()
    if ff.returncode:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {out} ({side} of the dancer, {char_h * k / d['height']:.2f} x their height)")
    return out
