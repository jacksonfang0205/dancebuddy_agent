"""DanceBuddy evaluation: the agent against baselines and its own ablations, on the same dances and character.

  python -m dancebuddy.evaluation prepare                         # perception on every dance in data/dances.json
  python -m dancebuddy.evaluation run     --systems pose_copy plain_copy rule_copy planner agent agent_no_looks agent_no_moves
  python -m dancebuddy.evaluation frames                          # preview frames of every run, for the pixel metrics
  python -m dancebuddy.evaluation metrics                         # measure every system's motion, write the results table
  python -m dancebuddy.evaluation summary                         # mean and 95% interval per system over the dances
  python -m dancebuddy.evaluation render  --dance ID --systems plain_copy agent     # optional: a side-by-side video
  python -m dancebuddy.evaluation apply   PLAN.json --dance synth                    # the planner baseline with a hand-written plan
  python -m dancebuddy.evaluation export  --name paper            # copy the runs (no videos, no frames) into results/paper

Runs go to runs/<dance id>/<system>/ (runs/ is not committed); results to results/results.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def dances(only: list[str] | None = None) -> list[dict]:
    ds = json.loads((DATA / "dances.json").read_text())["dances"]
    return [d for d in ds if not only or d["id"] in only]


def char_prefix(cid: str | None) -> Path:
    cs = json.loads((DATA / "characters.json").read_text())
    cid = cid or cs["default"]
    c = next((c for c in cs["characters"] if c["id"] == cid), None)
    return ROOT / (c["prefix"] if c else cid)


def run_dir(runs: Path, d: dict) -> Path:
    return runs / d["id"]


def cmd_prepare(a):
    from dancebuddy.agent.tools.perception.video import perceive
    from dancebuddy.evaluation.synth import make
    for d in dances(a.dance):
        rd = run_dir(a.runs, d)
        if (rd / "keypoints.npz").exists() and not a.force:
            print(f"{d['id']}: ready")
            continue
        rd.mkdir(parents=True, exist_ok=True)
        if d["video"] == "synth":
            make(rd)
            perceive(rd / "dancer.mp4", rd)
            (rd / "source.txt").write_text(str((rd / "dancer.mp4").resolve()))
        else:
            video = Path(d["video"]) if Path(d["video"]).is_absolute() else ROOT / d["video"]
            perceive(video, rd)
            (rd / "source.txt").write_text(str(video.resolve()))
        print(f"{d['id']}: perceived -> {rd}")


def cmd_run(a):
    from dancebuddy.evaluation.baselines import LLM_SYSTEMS, run_system
    char = char_prefix(a.char)
    for d in dances(a.dance):
        rd = run_dir(a.runs, d)
        for s in a.systems:
            if s in LLM_SYSTEMS and a.no_llm:
                continue
            # LLM runs differ from run to run: --repeats N keeps each as <system>__r<k>
            names = [s] if a.repeats == 1 or s not in LLM_SYSTEMS else [f"{s}__r{k}" for k in range(1, a.repeats + 1)]
            for out in names:
                if (rd / out / "curves.json").exists() and not a.force:
                    print(f"{d['id']}/{out}: done")
                    continue
                print(f"{d['id']}/{out} ...")
                try:
                    run_system(s, rd, char, attempts=a.attempts, looks=a.looks, model=a.model, out_name=out)
                except Exception as e:  # one failed run should not stop a sweep
                    print(f"{d['id']}/{out}: failed: {e}")


def _blender(script: str, args: list[str]) -> None:
    from dancebuddy.agent.tools.render import blender_cmd
    subprocess.run(blender_cmd(script, args), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def cmd_metrics(a):
    from dancebuddy.agent.tools.perception.video import load_keypoints
    from dancebuddy.evaluation import metrics as M
    char = char_prefix(a.char)
    rows = []
    for d in dances(a.dance):
        rd = run_dir(a.runs, d)
        if not (rd / "dance_score.json").exists():
            continue
        score, kp = json.loads((rd / "dance_score.json").read_text()), load_keypoints(rd / "keypoints.npz")
        for sd in sorted(p for p in rd.iterdir() if (p / "curves.json").exists() and (not a.systems or p.name in a.systems)):
            mpath = sd / "measure.json"
            if not mpath.exists() or a.force:
                _blender("measure_motion.py", ["--blend", str(char) + ".blend", "--curves", str(sd / "curves.json"),
                                               "--out", str(mpath), "--every", str(a.every)])
            measure = json.loads(mpath.read_text())
            shape = None
            if a.arms:
                spath = sd / "arm_shape.json"
                if not spath.exists() or a.force:
                    _blender("check_arm_shape.py", ["--blend", str(char) + ".blend", "--curves",
                                                    str(sd / "curves.json"), "--frames", "48", "--out", str(spath)])
                shape = json.loads(spath.read_text())
            row = {"dance": d["id"], "system": sd.name.split("__r")[0], "run": sd.name, **M.rhythm(measure, score), **M.fidelity(measure, kp),
                   **M.integrity(measure, shape), **M.cost(sd)}
            fdir = next((sd / f for f in ("frames", "preview") if list((sd / f).glob("frame_*.png"))), None)
            if fdir:
                from dancebuddy.evaluation.metrics.pixels import motion_from_dir, pixel_metrics
                info = fdir / "render_info.json"
                step = json.loads(info.read_text()).get("step", 1) if info.exists() else 1
                motion = motion_from_dir(fdir)
                row.update(pixel_metrics(M.np.repeat(motion, step), score))
            rows.append(row)
            print(f"{d['id']}/{sd.name}: " + ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("dance", "system")))
    if not rows:
        raise SystemExit("nothing to measure: run `python -m dancebuddy.evaluation prepare` and `run` first")
    cols = ["dance", "run", "accent_recall", "accent_chance", "beat_precision", "mean_offset_ms", "motion_corr", "arm_follow",
            "hands_in_frame", "arm_folds", "arm_sinking", "px_accent_recall", "px_beat_precision", "llm_calls",
            "cost_usd", "passed"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out} and {out.with_suffix('.md')}")


def cmd_frames(a):
    """Preview frames (EEVEE, half size) for every system run that has none, for the pixel metrics."""
    from concurrent.futures import ThreadPoolExecutor
    from dancebuddy.agent.tools.render import render_system
    char = char_prefix(a.char)
    todo = [(run_dir(a.runs, d), sd.name) for d in dances(a.dance) if run_dir(a.runs, d).exists()
            for sd in sorted(run_dir(a.runs, d).iterdir())
            if (sd / "curves.json").exists() and (not a.systems or sd.name.split("__r")[0] in a.systems)
            and (a.force or not list((sd / "preview").glob("frame_*.png")))]
    print(f"{len(todo)} runs to render")

    def one(job):
        rd, name = job
        try:
            render_system(rd, name, char, "eevee", preview=True)
        except Exception as e:
            print(f"{rd.name}/{name}: render failed: {e}")
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, todo))


def cmd_summary(a):
    """Mean and 95% interval per system over clips (each clip's repeats averaged first) from results.json."""
    import numpy as np
    rows = json.loads(Path(a.results).read_text())
    keys = ["accent_recall", "accent_chance", "beat_precision", "motion_corr", "arm_follow", "hands_in_frame",
            "arm_folds", "arm_sinking", "px_accent_recall", "px_beat_precision", "llm_calls", "cost_usd", "passed"]
    order = [s for s in ("pose_copy", "plain_copy", "rule_copy", "planner", "agent", "agent_no_looks", "agent_no_moves",
                         "agent_numbers") if any(r["system"] == s for r in rows)]
    out, table = {}, []
    for s in order:
        rs = [r for r in rows if r["system"] == s]
        out[s] = {"clips": len({r["dance"] for r in rs}), "runs": len(rs)}
        for k in keys:
            per_clip = {}
            for r in rs:
                if r.get(k) is not None:
                    per_clip.setdefault(r["dance"], []).append(float(r[k]))
            v = np.array([np.mean(x) for x in per_clip.values()])
            if len(v):
                ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
                # run-to-run spread: the std over repeats of the same clip, averaged over clips
                rep = [np.std(x, ddof=1) for x in per_clip.values() if len(x) > 1]
                out[s][k] = {"mean": round(float(v.mean()), 3), "ci95": round(float(ci), 3),
                             "repeat_sd": round(float(np.mean(rep)), 3) if rep else None}
    cols = ["accent_recall", "accent_chance", "px_accent_recall", "px_beat_precision", "motion_corr", "arm_follow",
            "hands_in_frame", "arm_folds", "arm_sinking", "passed", "cost_usd"]
    table = ["| system | runs | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for s in order:
        cell = lambda k: (f"{out[s][k]['mean']:.2f} ± {out[s][k]['ci95']:.2f}" if k in out[s] else "")
        table.append(f"| {s} | {out[s]['runs']} | " + " | ".join(cell(k) for k in cols) + " |")
    p = Path(a.results)
    p.with_name(p.stem + "_summary.json").write_text(json.dumps(out, indent=1))
    p.with_name(p.stem + "_summary.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


def cmd_render(a):
    from dancebuddy.agent.tools.render import compose, render_system
    rd = a.runs / a.dance
    for s in a.systems:
        render_system(rd, s, char_prefix(a.char), a.engine, preview=a.preview)
    compose(rd, a.systems, a.preview)


def cmd_apply(a):
    """The planner baseline with a hand-written plan (no LLM): compile, check."""
    from dancebuddy.evaluation.baselines.planner.checks import run_checks
    from dancebuddy.evaluation.baselines.planner.primitives import compile_plan
    from dancebuddy.agent.tools.character import spec as character
    rd = a.runs / a.dance
    score, card = json.loads((rd / "dance_score.json").read_text()), character.card(char_prefix(a.char))
    plan = json.loads(Path(a.plan).read_text())
    curves = compile_plan(plan, score, card)
    out = rd / a.name
    out.mkdir(parents=True, exist_ok=True)
    res = run_checks(curves, score, card)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    (out / "curves.json").write_text(json.dumps(curves))
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    print(f"{a.name}: passed={res['passed']} -> {out}")


KEEP = ("curves.json", "plan.json", "checks.json", "summary.json", "trace.json", "measure.json", "arm_shape.json")


def cmd_export(a):
    """Copy what the results are computed from into the repository: per dance its keypoints and dance score, per
    system its curves, plan, checks, summary, trace and measurements. No videos, no rendered frames. Anyone can then
    recompute the exact table with `metrics --runs results/<name>/runs` (no API key, no video)."""
    import shutil
    dest = RESULTS / a.name / "runs"
    for d in dances(a.dance):
        src = run_dir(a.runs, d)
        if not (src / "dance_score.json").exists():
            continue
        (dest / d["id"]).mkdir(parents=True, exist_ok=True)
        for f in ("keypoints.npz", "dance_score.json"):
            shutil.copy2(src / f, dest / d["id"] / f)
        for sd in sorted(p for p in src.iterdir() if (p / "curves.json").exists()):
            out = dest / d["id"] / sd.name
            out.mkdir(parents=True, exist_ok=True)
            for f in KEEP:
                if (sd / f).exists():
                    shutil.copy2(sd / f, out / f)
        print(f"{d['id']}: exported -> {dest / d['id']}")
    res = RESULTS / "results.json"
    if res.exists():
        for f in (res, res.with_suffix(".md")):
            shutil.copy2(f, RESULTS / a.name / f.name)
    print(f"recompute with: python -m dancebuddy.evaluation metrics --runs {dest.relative_to(ROOT)} --out "
          f"{(RESULTS / a.name / 'results.json').relative_to(ROOT)}")


def main(argv=None):
    from dancebuddy.evaluation.baselines import SYSTEMS
    p = argparse.ArgumentParser(prog="dancebuddy.evaluation", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s, systems=False):
        s.add_argument("--runs", type=Path, default=ROOT / "runs", help="where runs go (default runs/)")
        s.add_argument("--char", help="character id from data/characters.json (default plush)")
        s.add_argument("--dance", nargs="*", help="dance ids (default: all in dances.json)")
        if systems:
            s.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
        s.add_argument("--force", action="store_true", help="redo what exists")

    s = sub.add_parser("prepare"); s.set_defaults(fn=cmd_prepare); common(s)
    s = sub.add_parser("run"); s.set_defaults(fn=cmd_run); common(s, systems=True)
    s.add_argument("--attempts", type=int, default=4); s.add_argument("--looks", type=int, default=4)
    s.add_argument("--model"); s.add_argument("--no-llm", action="store_true", help="only the systems without an LLM")
    s.add_argument("--repeats", type=int, default=1, help="runs of each LLM system per dance")
    s = sub.add_parser("metrics"); s.set_defaults(fn=cmd_metrics); common(s)
    s.add_argument("--systems", nargs="*"); s.add_argument("--every", type=int, default=2, help="measure every n-th frame")
    s.add_argument("--arms", action="store_true", help="also check arm folds / sinking (slower)")
    s.add_argument("--out", default=str(RESULTS / "results.json"))
    s = sub.add_parser("frames"); s.set_defaults(fn=cmd_frames); common(s)
    s.add_argument("--systems", nargs="*"); s.add_argument("--jobs", type=int, default=3)
    s = sub.add_parser("summary"); s.set_defaults(fn=cmd_summary)
    s.add_argument("--results", default=str(RESULTS / "results.json"))
    s = sub.add_parser("render"); s.set_defaults(fn=cmd_render)
    s.add_argument("--runs", type=Path, default=ROOT / "runs"); s.add_argument("--char")
    s.add_argument("--dance", required=True); s.add_argument("--systems", nargs="+", required=True)
    s.add_argument("--engine", default="cycles"); s.add_argument("--preview", action="store_true")
    s = sub.add_parser("export"); s.set_defaults(fn=cmd_export); common(s)
    s.add_argument("--name", default="paper", help="results/<name>/ (default paper)")
    s = sub.add_parser("apply"); s.set_defaults(fn=cmd_apply)
    s.add_argument("plan"); s.add_argument("--runs", type=Path, default=ROOT / "runs"); s.add_argument("--char")
    s.add_argument("--dance", default="synth"); s.add_argument("--name", default="planner_handwritten")
    a = p.parse_args(argv)
    if isinstance(getattr(a, "dance", None), str) and a.cmd not in ("render", "apply"):
        a.dance = [a.dance]
    a.fn(a)


if __name__ == "__main__":
    main()
