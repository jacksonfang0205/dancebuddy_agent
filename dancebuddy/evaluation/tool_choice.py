"""Which perception tools does the agent pick for which request? Runs the full agent (no questions answered) on a
few requests and writes, per request, the tools it called in order, whether it ran pose tracking, the video it
made, model calls, cost (from the LLM ledger, so the reviewer's looks and describe_segment are included) and time.

  python -m dancebuddy.evaluation.tool_choice [--only ID ...]
  -> results/tool_choice/{ID}.json, results/tool_choice/table.{csv,md}
"""

from __future__ import annotations

import argparse
import csv
import json
import time

from dancebuddy import llm
from dancebuddy.agent.session import AgentSession
from dancebuddy.sandbox import ROOT

V = "../final_project_dancer_vidoes"
REQUESTS = [
    ("follow", "has a dancer video, wants the copy",
     f"Make plush_soft dance like the girl in '{V}/midpoint set/dance2.mp4'. A preview is fine."),
    ("free", "no video, no music",
     "Just make my plush (plush_soft) dance, something cheerful, about 8 seconds. A preview is fine."),
    ("song", "a song, beat only",
     "Make plush_soft bounce to the beat of demo_inputs/song.mp3. A preview is fine."),
    ("music_not_moves", "a dancer video, but only its music wanted",
     f"Use the music of '{V}/good1.mp4' but don't copy the person: give plush_soft its own dance to it. "
     "A preview is fine."),
    ("tricky_copy", "a dancer video with a turn, wants the copy",
     f"Copy the dancer in '{V}/midpoint set/dance3.mp4' onto plush_soft; she turns around at some point, get that "
     "right. A preview is fine."),
]
PERCEPTION = ("detect_pose", "detect_beats", "describe_segment", "new_dance")


def run_one(rid: str, kind: str, text: str, out_dir) -> dict:
    spent0, t0 = llm.spent(), time.time()
    s = AgentSession(log=lambda *_: None)
    reply = s.send(text)
    s.save(out_dir / f"{rid}_trace.json")
    tools = [t["tool"] for t in s.tool_log]
    videos = [json.loads(m["content"]).get("video") for m in s.messages
              if m.get("role") == "tool" and '"video"' in (m.get("content") or "")]
    row = {"id": rid, "request_kind": kind, "request": text,
           "perception_tools": [t for t in tools if t in PERCEPTION],
           "pose_tracked": "detect_pose" in tools, "beats_only": "detect_beats" in tools and "detect_pose" not in tools,
           "composed": "new_dance" in tools,
           "plans": tools.count("submit_plan"), "looks": tools.count("look_at_frames"),
           "geometry_checks": tools.count("check_arm_geometry"), "tool_calls": len(tools), "tools_in_order": tools,
           "errors": [t for t in s.tool_log if t["error"]], "video": next((v for v in reversed(videos) if v), None),
           "llm_calls": s.calls, "cost_usd": round(llm.spent() - spent0, 3), "minutes": round((time.time() - t0) / 60, 1),
           "reply": reply}
    (out_dir / f"{rid}.json").write_text(json.dumps(row, indent=1))
    return row


def table(out_dir) -> None:
    rows = [json.loads((out_dir / f"{rid}.json").read_text()) for rid, *_ in REQUESTS if (out_dir / f"{rid}.json").exists()]
    cols = ["id", "request_kind", "perception_tools", "pose_tracked", "composed", "plans", "looks", "geometry_checks",
            "tool_calls", "llm_calls", "cost_usd", "minutes", "video"]
    with open(out_dir / "table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([" > ".join(r[c]) if isinstance(r[c], list) else r[c] for c in cols])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(" > ".join(r[c]) if isinstance(r[c], list) else str(r[c]) for c in cols) + " |"
           for r in rows]
    md.append(f"\nTotal: {sum(r['cost_usd'] for r in rows):.2f} USD, {sum(r['minutes'] for r in rows):.0f} min")
    (out_dir / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / "tool_choice"
    out.mkdir(parents=True, exist_ok=True)
    if not a.table_only:
        for rid, kind, text in REQUESTS:
            if a.only and rid not in a.only:
                continue
            print(f"== {rid}: {text}", flush=True)
            r = run_one(rid, kind, text, out)
            print(f"   {r['perception_tools']} plans={r['plans']} looks={r['looks']} ${r['cost_usd']} "
                  f"{r['minutes']} min -> {r['video']}", flush=True)
    table(out)


if __name__ == "__main__":
    main()
