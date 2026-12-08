"""python -m dancebuddy_agentic VIDEO CHARACTER [--name NAME] [--model M] [--budget USD] [--no-render]

Runs the agent on one clip and one character file (.blend / .glb / .gltf / .fbx / .obj, rigged or not), then renders
the chosen version. Output: runs/<clip>/<name>/ (final/dance.mp4, final/side_by_side.mp4, transcript.md, ...).
"""

import argparse
import json
from pathlib import Path

from .agent import Agent, render_final
from .compose import compose
from .config import MODEL, RUNS


def main():
    p = argparse.ArgumentParser(prog="python -m dancebuddy_agentic")
    p.add_argument("video")
    p.add_argument("character")
    p.add_argument("--name", default="", help="run name (default: character file name)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--budget", type=float, default=3.5, help="LLM spend cap for the run, USD")
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args()
    video, char = Path(a.video).resolve(), Path(a.character).resolve()
    run = RUNS / video.stem / (a.name or char.stem)
    s = Agent(video, char, run, model=a.model, budget=a.budget, max_turns=a.max_turns).run()
    print(json.dumps({k: s[k] for k in ("cost_usd", "versions", "final", "tool_calls", "seconds")}, indent=1,
                     default=str))
    if s["final"] and not a.no_render:
        render_final(run, video)
        out, n = compose(run / "final" / "side_by_side.mp4", video, [(a.name or char.stem, run / "final" / "frames")])
        print("video:", out)


if __name__ == "__main__":
    main()
