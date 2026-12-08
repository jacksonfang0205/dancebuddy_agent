"""The dancer, measured: MediaPipe pose per frame, a few generic signals, and the music's beats.

Nothing here decides anything about the dance (no events, no thresholds); it only measures.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

from .config import POSE_MODEL

LANDMARKS = ["nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
             "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
             "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
             "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
             "right_ankle", "left_heel", "right_heel", "left_foot_index", "right_foot_index"]
MAIN = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
J = {n: i for i, n in enumerate(LANDMARKS)}


# ---------------------------------------------------------------- pose

def extract_pose(video: Path, out: Path) -> dict:
    if out.exists():
        d = np.load(out)
        return {k: d[k] for k in ("world", "image", "visibility")} | {"fps": float(d["fps"])}
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    opts = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    world, image, vis = [], [], []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps))
            if res.pose_landmarks:
                image.append([[p.x, p.y, p.z] for p in res.pose_landmarks[0]])
                world.append([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]])
                vis.append([p.visibility or 0.0 for p in res.pose_landmarks[0]])
            else:
                image.append(np.full((33, 3), np.nan))
                world.append(np.full((33, 3), np.nan))
                vis.append(np.zeros(33))
            i += 1
    cap.release()
    world, image, vis = (np.array(a, float) for a in (world, image, vis))
    world, image = _fill(world), _fill(image)
    np.savez_compressed(out, world=world, image=image, visibility=vis, fps=fps)
    return {"world": world, "image": image, "visibility": vis, "fps": fps}


def _fill(a):
    ok = ~np.isnan(a[:, 0, 0])
    if not ok.any():
        raise RuntimeError("no person found in the video")
    idx = np.arange(len(a))
    out = a.copy()
    for j in range(a.shape[1]):
        for k in range(a.shape[2]):
            out[:, j, k] = np.interp(idx, idx[ok], a[ok, j, k])
    return out


# ---------------------------------------------------------------- signals

def signals(pose: dict, aspect: float) -> dict:
    """Generic per-frame measurements. Image units are frame heights (x scaled by the aspect ratio so x and y
    match); 'dancer heights' divide by the dancer's median standing height in the image."""
    img = gaussian_filter1d(pose["image"], 1.0, axis=0, mode="nearest")
    w = gaussian_filter1d(pose["world"], 1.0, axis=0, mode="nearest")
    fps = pose["fps"]
    x, y = img[..., 0] * aspect, img[..., 1]
    feet = {s: [J[f"{s}_ankle"], J[f"{s}_heel"], J[f"{s}_foot_index"]] for s in ("left", "right")}
    foot_y = {s: y[:, idx].max(1) for s, idx in feet.items()}
    lowest = np.maximum(foot_y["left"], foot_y["right"])
    win = int(round(1.5 * fps)) | 1
    floor = uniform_filter1d(maximum_filter1d(lowest, win, mode="nearest"), win, mode="nearest")
    height = np.median(lowest - y[:, J["nose"]]) * 1.08
    hip = (img[:, J["left_hip"]] + img[:, J["right_hip"]]) / 2
    sh_w = w[:, J["left_shoulder"]] - w[:, J["right_shoulder"]]
    hip_w = w[:, J["left_hip"]] - w[:, J["right_hip"]]
    s = {
        "hip_x": hip[:, 0] * aspect,
        "hip_y": hip[:, 1],
        "floor_y_estimate": floor,
        "hip_height": (floor - hip[:, 1]) / height,
        "left_foot_height": (floor - foot_y["left"]) / height,
        "right_foot_height": (floor - foot_y["right"]) / height,
        "shoulder_yaw_deg": np.degrees(np.arctan2(-sh_w[:, 2], sh_w[:, 0])),
        "hip_yaw_deg": np.degrees(np.arctan2(-hip_w[:, 2], hip_w[:, 0])),
        "body_speed": np.linalg.norm(np.gradient(w[:, [J[n] for n in MAIN]], axis=0), axis=2).mean(1) * fps,
    }
    meta = {"dancer_height_frame_units": float(height),
            "notes": {"hip_x/hip_y/floor_y_estimate": "image, frame heights (x from the left edge, y down)",
                      "hip_height, *_foot_height": "above the floor estimate (running max of the lower foot over "
                                                   "1.5 s), in dancer heights",
                      "*_yaw_deg": "0 = facing the camera; positive = turned toward the dancer's right (from MediaPipe "
                                   "depth, which is noisy and can mirror when the dancer faces away)",
                      "body_speed": "mean speed of the main joints, m/s (world landmarks)"}}
    return {k: v.astype(float) for k, v in s.items()}, meta


# ---------------------------------------------------------------- music

SR, HOP, NFFT = 22050, 512, 2048


def beats(video: Path) -> dict:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le",
                        "-"], capture_output=True)
    y = np.frombuffer(p.stdout, np.float32).astype(float)
    if len(y) < SR:
        return {"bpm": None, "beats_s": [], "strength": [], "note": "no sound track"}
    n = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.log1p(100 * np.abs(np.fft.rfft(y[idx] * np.hanning(NFFT), axis=1)))
    flux = np.r_[0.0, np.maximum(0.0, np.diff(spec, axis=0)).sum(1)]
    flux = np.maximum(flux - uniform_filter1d(flux, 16), 0)
    env = flux / (flux.std() + 1e-9)
    rate = SR / HOP
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    lags = np.arange(int(rate * 60 / 180), int(rate * 60 / 70) + 1)
    bpm_c = 60 * rate / lags
    bpm = float(bpm_c[np.argmax(ac[lags] * np.exp(-0.5 * (np.log2(bpm_c / 120) / 0.9) ** 2))])
    period = rate * 60 / bpm
    score, back = env.copy(), -np.ones(len(env), int)
    lo, hi = int(round(period / 2)), int(round(2 * period))
    for t in range(lo, len(env)):
        prev = np.arange(max(0, t - hi), t - lo + 1)
        if len(prev) == 0:
            continue
        cand = score[prev] - 100 * np.log((t - prev) / period) ** 2
        k = int(np.argmax(cand))
        score[t], back[t] = env[t] + cand[k], prev[k]
    t = int(len(env) - 1 - np.argmax(score[::-1][:int(period) + 1]))
    bt = [t]
    while back[t] >= 0:
        t = int(back[t])
        bt.append(t)
    bt = bt[::-1]
    strength = [float(env[max(0, b - 2):b + 3].max()) for b in bt]
    top = max(strength) or 1
    return {"bpm": round(bpm, 1), "beats_s": [round(b / rate, 3) for b in bt],
            "strength": [round(s / top, 2) for s in strength]}


# ---------------------------------------------------------------- frames

def video_info(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def frame_at(video: Path, f: int, height: int = 480) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
    ok, im = cap.read()
    cap.release()
    if not ok:
        im = np.zeros((height, height * 9 // 16, 3), np.uint8)
    return cv2.resize(im, (int(im.shape[1] * height / im.shape[0]), height), interpolation=cv2.INTER_AREA)


def label(im, text, scale=0.55):
    im = im.copy()
    for col, th in (((255, 255, 255), 4), ((0, 0, 0), 1)):
        cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th + 1, cv2.LINE_AA)
    return im


def dancer_sheet(video: Path, times: list[float], fps: float, out: Path, height: int = 400) -> Path:
    tiles = [label(frame_at(video, int(round(t * fps)), height), f"t={t:.2f}s") for t in times]
    cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


# ---------------------------------------------------------------- all

def perceive(video: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    info = video_info(video)
    pose = extract_pose(video, out / "pose.npz")
    sig, meta = signals(pose, info["width"] / info["height"])
    music = beats(video)
    n = len(pose["world"])
    np.savez_compressed(out / "signals.npz", **sig)
    summary = {"video": str(video), "landmarks": LANDMARKS, "fps": pose["fps"], "n_frames": n, "duration_s": round(n / pose["fps"], 3),
               "width": info["width"], "height": info["height"], "music": music, "signals_meta": meta,
               "visibility_mean": {name: round(float(pose["visibility"][:, J[name]].mean()), 2) for name in MAIN}}
    (out / "dancer.json").write_text(json.dumps(summary, indent=1))
    return {"pose": pose, "signals": sig, "summary": summary}


def table(d: dict, step_s: float = 0.2, joints=None, t0=0.0, t1=None) -> str:
    """Text table of world landmarks (x y z per joint, metres) and the signals, every step_s seconds."""
    pose, sig, fps = d["pose"], d["signals"], d["summary"]["fps"]
    joints = joints or MAIN
    n = len(pose["world"])
    t1 = n / fps if t1 is None else t1
    idx = [i for i in range(0, n, max(1, int(round(step_s * fps)))) if t0 <= i / fps <= t1]
    keys = ["hip_x", "hip_y", "hip_height", "left_foot_height", "right_foot_height", "shoulder_yaw_deg", "body_speed"]
    head = "t | " + " ".join(keys) + " | " + " ".join(f"{j}(x,y,z)" for j in joints)
    rows = [head]
    for i in idx:
        s = " ".join(f"{sig[k][i]:.3f}" if "yaw" not in k else f"{sig[k][i]:.0f}" for k in keys)
        w = " ".join(",".join(f"{v:.2f}" for v in pose["world"][i, J[j]]) for j in joints)
        rows.append(f"{i / fps:.2f} | {s} | {w}")
    return "\n".join(rows)
