"""The agent loop: the LLM perceives the character and the dancer through tools, writes transfer code, looks at
the result and revises. Everything is logged to runs/<clip>/<character>/."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path

from . import dancer as dz
from .config import MODEL
from .llm import Client, image_part
from .prompts import FIRST, LOW_BUDGET, NUDGE, SYSTEM
from .tools import MAX_VERSIONS, VIEW_NAMES, Workspace, blender


def fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


NUM = {"type": "number"}
TOOLS = [
    fn("render_views", "Render the character with a metre grid and world axes from several directions "
       "(orthographic). At rest by default; give version and frame_s to see a posed moment.",
       {"views": {"type": "array", "items": {"type": "string", "enum": VIEW_NAMES}},
        "bones": {"type": "boolean", "description": "draw and label the armature's bones"},
        "version": {"type": "integer"}, "frame_s": NUM}),
    fn("get_rig", "The raw armature: every bone's name, parent, deform flag, head, tail, length and rest axes.", {}),
    fn("measure_mesh", "Per deform bone: share of the mesh it drives, centroid, bounding box, extent along the "
       "bone, radius, and which other bones' regions it touches (from the vertex weights).", {}),
    fn("set_facing", "Turn the whole character about the vertical axis (degrees, positive = counter-clockwise "
       "seen from above) so that its front faces the front camera (-Y). Re-prepares the character.",
       {"yaw_deg": NUM}, ["yaw_deg"]),
    fn("build_skeleton", "Only for a character without an armature: create bones (world metres, the character "
       "stands on z=0) and skin the mesh to them automatically. Returns views with the bones and the measurements.",
       {"bones": {"type": "array", "items": {"type": "object", "properties": {
           "name": {"type": "string"}, "parent": {"type": ["string", "null"]},
           "head": {"type": "array", "items": NUM}, "tail": {"type": "array", "items": NUM}},
           "required": ["name", "head", "tail"]}}}, ["bones"]),
    fn("look_at_dancer", "Frames of the dance video at the given times (up to 8).",
       {"times": {"type": "array", "items": NUM}}, ["times"]),
    fn("dancer_table", "Table of the dancer's signals and world landmarks for a time range.",
       {"start_s": NUM, "end_s": NUM, "step_s": NUM,
        "joints": {"type": "array", "items": {"type": "string"}, "description": "landmark names"}}),
    fn("write_transfer", f"Save and run a complete transfer module (defines transfer(dancer, rig)). A run that "
       f"works becomes the next version (at most {MAX_VERSIONS}); returns its numeric checks.",
       {"code": {"type": "string"}, "notes": {"type": "string", "description": "what this version does / changes"}},
       ["code"]),
    fn("preview", "Render a version at chosen moments (up to 6) with the fixed dance camera, under the dancer's "
       "frames at the same moments.",
       {"version": {"type": "integer"}, "times": {"type": "array", "items": NUM},
        "view": {"type": "string", "enum": ["front", "side", "three_quarter", "back"]}}, ["version", "times"]),
    fn("finish", "Pick the version to keep and describe the transfer rules it uses.",
       {"version": {"type": "integer"}, "rules_summary": {"type": "string"}, "reason": {"type": "string"}},
       ["version", "rules_summary"]),
]


class Agent:
    def __init__(self, video, character, run_dir, model=MODEL, budget=3.5, max_turns=40):
        self.ws = Workspace(video, character, run_dir)
        self.dir = Path(run_dir)
        self.client = Client(model=model)
        self.model, self.budget, self.max_turns = model, budget, max_turns
        self.transcript = open(self.dir / "transcript.md", "w")
        self.calls_log = open(self.dir / "llm_calls.jsonl", "w")
        self.tool_count = {}

    def log(self, s):
        self.transcript.write(s + "\n")
        self.transcript.flush()

    def first_message(self):
        d = self.ws.dancer
        s = d["summary"]
        m = s["music"]
        step = 0.25
        return FIRST.format(char=self.ws.char_summary(), video=Path(s["video"]).name, n=s["n_frames"], fps=s["fps"],
                            dur=s["duration_s"], w=s["width"], h=s["height"], bpm=m["bpm"], beats=m["beats_s"],
                            strength=m.get("strength"), notes=json.dumps(s["signals_meta"]["notes"]),
                            dh=s["signals_meta"]["dancer_height_frame_units"], vis=s["visibility_mean"], step=step,
                            table=dz.table(d, step))

    def dispatch(self, name, args):
        ws = self.ws
        if name == "render_views":
            return ws.render_views(args.get("views"), bool(args.get("bones")), args.get("version"),
                                   args.get("frame_s"))
        if name == "get_rig":
            return ws.get_rig()
        if name == "measure_mesh":
            return ws.measure_mesh()
        if name == "set_facing":
            return ws.set_facing(args["yaw_deg"])
        if name == "build_skeleton":
            return ws.build_skeleton(args["bones"])
        if name == "look_at_dancer":
            return ws.look_at_dancer(args["times"])
        if name == "dancer_table":
            return ws.dancer_table(args.get("start_s", 0), args.get("end_s"), args.get("step_s", 0.2),
                                   args.get("joints"))
        if name == "write_transfer":
            return ws.write_transfer(args["code"], args.get("notes", ""))
        if name == "preview":
            return ws.preview(args["version"], args["times"], args.get("view", "front"))
        if name == "finish":
            r = ws.finish(args["version"], args.get("reason", ""))
            if ws.final:
                ws.final["rules_summary"] = args.get("rules_summary", "")
            return r
        return f"unknown tool {name}", []

    def run(self):
        t0 = time.time()
        system = SYSTEM.format(max_versions=MAX_VERSIONS, max_turns=self.max_turns, budget=self.budget)
        first = self.first_message()
        (self.dir / "prompt_system.md").write_text(system)
        (self.dir / "prompt_first.md").write_text(first)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": first}]
        self.log(f"# Run {self.dir}\nmodel {self.model}, budget ${self.budget}\n\n## First message\n\n{first}\n")
        nudges, warned = 0, False
        for turn in range(self.max_turns):
            r = self.client.chat(messages, TOOLS)
            msg = r["message"]
            self.calls_log.write(json.dumps({"turn": turn, **r["usage"], "finish_reason": r["finish_reason"]}) + "\n")
            self.calls_log.flush()
            keep = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                keep["tool_calls"] = msg["tool_calls"]
            if msg.get("reasoning_details"):
                keep["reasoning_details"] = msg["reasoning_details"]
            messages.append(keep)
            u = r["usage"]
            self.log(f"\n## Turn {turn} (in {u['prompt_tokens']}, cached {u['cached_tokens']}, out "
                     f"{u['completion_tokens']}, ${u['cost']:.3f}, total ${self.client.cost:.3f})\n\n"
                     f"{msg.get('content') or ''}")
            print(f"turn {turn}: ${self.client.cost:.3f} " +
                  ", ".join(tc["function"]["name"] for tc in msg.get("tool_calls") or []), flush=True)
            calls = msg.get("tool_calls") or []
            if not calls:
                if self.ws.final or nudges >= 2:
                    break
                nudges += 1
                messages.append({"role": "user", "content": NUDGE})
                continue
            images = []
            for tc in calls:
                name = tc["function"]["name"]
                self.tool_count[name] = self.tool_count.get(name, 0) + 1
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError as e:
                    args, text, imgs = {}, f"could not parse the arguments as JSON: {e}", []
                else:
                    try:
                        text, imgs = self.dispatch(name, args)
                    except Exception as e:  # report tool failures to the agent
                        text, imgs = f"tool error: {e}\n{traceback.format_exc()[-1500:]}", []
                shown = {k: (v if k != "code" else f"<{len(v)} chars, saved in versions/>") for k, v in args.items()}
                self.log(f"\n**{name}** {json.dumps(shown)[:1500]}\n\n```\n{text[:6000]}\n```\n" +
                         "".join(f"\n![]({Path(p).resolve()})" for p in imgs))
                text = f"{text}\n\n[spent so far ${self.client.cost:.2f} of ${self.budget:.2f}]"
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
                images += [(name, p) for p in imgs]
            if images:
                parts = [{"type": "text", "text": "Images from: " + ", ".join(f"{n} ({Path(p).name})"
                                                                         for n, p in images)}]
                parts += [image_part(p) for _, p in images]
                messages.append({"role": "user", "content": parts})
            if self.ws.final:
                break
            if not warned and self.client.cost > 0.8 * self.budget:
                warned = True
                messages.append({"role": "user", "content": LOW_BUDGET.format(spent=self.client.cost,
                                                                               budget=self.budget)})
            if self.client.cost > self.budget:
                self.log("\n**Budget exceeded; stopping.**")
                break
        forced = False
        if not self.ws.final and self.ws.versions:
            forced = True
            v = max(self.ws.versions)
            self.ws.final = {"version": v, "reason": "not chosen by the agent (stopped by limits); latest version",
                             "rules_summary": ""}
        summary = {"model": self.model, "cost_usd": round(self.client.cost, 4), "llm_calls": len(self.client.calls),
                   "tool_calls": self.tool_count, "versions": len(self.ws.versions), "final": self.ws.final,
                   "forced_final": forced, "seconds": round(time.time() - t0, 1),
                   "character": str(self.ws.character), "video": str(self.ws.video),
                   "usage": self.client.calls}
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        if self.ws.final:
            v = self.ws.versions[self.ws.final["version"]]
            fin = self.dir / "final"
            if fin.exists():
                shutil.rmtree(fin)
            fin.mkdir()
            for f in ("transfer.py", "curves.json", "notes.md", "checks.txt"):
                if (v["dir"] / f).exists():
                    shutil.copy(v["dir"] / f, fin / f)
            (fin / "rules.md").write_text(f"# Transfer rules (version {self.ws.final['version']})\n\n"
                                          f"{self.ws.final.get('rules_summary', '')}\n\n## Why this version\n\n"
                                          f"{self.ws.final.get('reason', '')}\n")
        self.log(f"\n## Done\n{json.dumps({k: summary[k] for k in ('cost_usd', 'versions', 'final', 'tool_calls')}, default=str)}")
        return summary


def render_final(run_dir: Path, video: Path, engine_samples=16):
    run_dir = Path(run_dir)
    fin = run_dir / "final"
    frames = fin / "frames"
    if frames.exists():
        shutil.rmtree(frames)
    blender("animate.py", "--char", run_dir / "character", "--curves", fin / "curves.json", "--all", "--out", frames,
            "--size", "540x960", "--samples", engine_samples, timeout=7200)
    fps = json.loads((fin / "curves.json").read_text())["fps"]
    out = fin / "dance.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.6f}", "-i", str(frames / "frame_%04d.png"),
                    "-i", str(video), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-c:a", "aac", "-shortest", str(out)], check=True)
    return out
