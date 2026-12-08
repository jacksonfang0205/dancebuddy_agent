"""Side-by-side video: the original clip, then rendered frame folders, labelled, with the clip's sound.

  python -m dancebuddy_agentic.compose OUT.mp4 VIDEO "label=frames_dir" ["label=frames_dir" ...]
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def compose(out, video, panels, H=640):
    out = Path(out)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(round(H * 9 / 16)) // 2 * 2
    frames = [sorted(Path(d).glob("frame_*.png")) for _, d in panels]
    n = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), *[len(f) for f in frames])
    tmp = out.with_suffix(".noaudio.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                          f"{W * (1 + len(panels))}x{H}", "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-crf", "20",
                          "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    labels = ["original"] + [lab for lab, _ in panels]
    for i in range(n):
        ok, v = cap.read()
        if not ok:
            break
        tiles = [cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)]
        tiles += [cv2.resize(cv2.imread(str(f[i])), (W, H), interpolation=cv2.INTER_AREA) for f in frames]
        row = np.hstack(tiles)
        for k, lab in enumerate(labels):
            for col, th in (((255, 255, 255), 4), ((0, 0, 0), 1)):
                cv2.putText(row, lab, (W * k + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th + 1, cv2.LINE_AA)
        p.stdin.write(row.tobytes())
    p.stdin.close()
    p.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-i", str(video), "-map", "0:v", "-map",
                    "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)], check=True)
    tmp.unlink()
    return out, n


if __name__ == "__main__":
    out, video, *rest = sys.argv[1:]
    print(compose(out, video, [tuple(x.split("=", 1)) for x in rest]))
