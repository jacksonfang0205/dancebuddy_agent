# DanceBuddy, pure agent

An LLM agent makes **any** 3D character dance along with a person in a video. Only machine work is
deterministic (pose estimation, measurement, beat tracking, rendering, applying curves, geometric checks). Every
judgement about how the dancer's motion maps onto the character is made by the agent, which looks at the
character, looks at the dancer, writes the transfer code itself, looks at the result and revises it.

Nothing in here knows anything about a particular character: no body-part names, no colours, no hand-written
character cards, no move vocabulary, no constants taken from one model. The camera is framed from the character's
bounding box.

**Standalone.** This folder is a separate, self-contained package: it does not import anything from the
repo's `dancebuddy/` package (no retarget, legs or plan code). It only shares the repo's virtualenv, `.env` and the
MediaPipe pose model in `assets/`.

## Run it

From the repo root, set up the environment once (see the top-level README):

```bash
uv sync --extra render          # bpy, mediapipe, opencv, scipy, httpx
cp .env.example .env            # put your OPENROUTER_API_KEY in .env
curl -L -o assets/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

Then run the agent from inside this folder:

```bash
cd dancebuddy_agentic
../.venv/bin/python -m dancebuddy_agentic path/to/VIDEO.mp4 path/to/CHARACTER.{blend,glb,gltf,fbx,obj}
```

`VIDEO.mp4` is any single-dancer clip (e.g. one in `../data/videos/`, not in git) and `CHARACTER` any model file
(e.g. `../assets/plush_soft.blend`). Defaults can be overridden with env vars: `DANCEBUDDY_ENV` (path to the `.env`,
default `../.env`), `DANCEBUDDY_POSE_MODEL` (default `../assets/pose_landmarker_full.task`), `DANCEBUDDY_PY` (the
Python used for Blender/bpy subprocesses, default the current one), `DANCEBUDDY_MODEL`.

Options: `--name NAME` (run folder name, default the file name), `--model` (default
`anthropic/claude-fable-5.2`, or env `DANCEBUDDY_MODEL`), `--budget USD` (LLM spend cap per run, default 3.5),
`--max-turns`, `--no-render`.

Output in `runs/<clip>/<name>/`:

| file | what |
|---|---|
| `final/side_by_side.mp4` | original video next to the character, with sound |
| `final/dance.mp4`, `final/frames/` | the character's dance (EEVEE, 540x960) |
| `final/transfer.py`, `final/curves.json` | the agent's chosen transfer code and its output |
| `final/rules.md` | the agent's own summary of its transfer rules and why it chose that version |
| `versions/vK/` | every working version: code, notes, checks, previews; `failed_N/` for runs that crashed |
| `transcript.md` | the whole conversation: reasoning, tool calls, tool results, images |
| `llm_calls.jsonl`, `summary.json` | tokens and cost per call; totals |
| `character/` | the prepared character (`prepared.blend`, `rig.json`, `mesh.json`, built skeleton if any) |
| `views/`, `dancer_looks/` | images the agent asked for |

The dancer's measurements are shared by all characters of a clip in `runs/<clip>/dancer/`.

To put several results side by side:

```bash
../.venv/bin/python -m dancebuddy_agentic.compose out.mp4 VIDEO.mp4 "label=frames_dir" ...
```

## What is deterministic, what the agent decides

Deterministic (generic machine work):

- `dancer.py`: MediaPipe Pose (33 landmarks, world + image), measured signals (hip position and height, foot
  heights above a running floor estimate, shoulder/hip yaw, body speed; no event detection, no thresholds), beat
  tracking from the sound (onset flux + dynamic programming), video frames.
- `blender/prepare.py`: loads any character file, keeps the armature and the meshes it deforms (or all solid meshes
  if there is none), stands it on z=0, makes a decimated skinned copy for the checks.
- `blender/views.py`: orthographic views with a metre grid, world axes and optionally labelled bones.
- `blender/rig_info.py`: raw armature (`get_rig`) and per-bone mesh regions from vertex weights (`measure_mesh`).
- `blender/build_rig.py`: when there is no armature, builds the skeleton **the agent proposes** and skins it with
  heat weights on a voxel-remeshed copy (largest shell, scaled up; coarser voxels if heat fails), transferred to the
  real mesh.
- `blender/animate.py`: applies `curves.json` (`<bone>.quat`, `<bone>.loc`, `<bone>.scale`), renders frames with a
  camera framed from the rest bounding box, and measures the geometric checks: in frame, lowest point vs floor,
  one bone region sinking into another (closest point on that region's surface, away from its edges, not counting
  what already overlaps at rest).
- `harness.py`: runs the agent's module in a subprocess (300 s limit) and validates its output.
- `kin.py`: rotation maths the agent's code may import (quaternions, aim a bone, world rotation -> bone channel).
- `llm.py`: OpenRouter client with tool calling and prompt caching.

The agent (`agent.py`, `prompts.py`, `tools.py`) decides: which way the character faces, the skeleton (if it has
none), what each part of the character should follow, how strongly, with what smoothing and timing, what to do with
the dancer's parts the character does not have and with the character's parts the dancer does not have, which
moments to inspect, whether a check result is a problem, when to stop, and which version to keep. It gets at most
5 working versions (first try + 4 revisions) and a spend cap.

Tools: `render_views`, `get_rig`, `measure_mesh`, `set_facing`, `build_skeleton`, `look_at_dancer`,
`dancer_table`, `write_transfer`, `preview`, `finish`.
