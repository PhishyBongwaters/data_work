#!/usr/bin/env python3
"""Build a held-out eval pack from a tagged media pool.

Frames + an anonymized manifest go to the inference host; ground
truth (truth.json) stays on the pool host so the model never sees
filenames or labels. Paths come from the environment:
  MEDIA_POOL      directory holding the pool files
  MEDIA_POOL_DB   SQLite index (pool_index table)
  FFMPEG_BIN      ffmpeg binary (default: ffmpeg on PATH)
  FFMPEG_LIB_DIR  optional LD_LIBRARY_PATH for ffmpeg
  EVAL_OUT        output directory (default ~/vision-eval)
  TAXONOMY_FILE   taxonomy JSON (default taxonomy.json beside script)
"""
import collections
import json
import os
import shutil
import sqlite3
import subprocess
import sys

POOL = os.path.expanduser(os.environ.get("MEDIA_POOL", "~/media-pool"))
DB = os.path.expanduser(os.environ.get("MEDIA_POOL_DB", "~/media-pool.db"))
OUT = os.path.expanduser(os.environ.get("EVAL_OUT", "~/vision-eval"))
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFMPEG_LIB = os.environ.get("FFMPEG_LIB_DIR", "")
FRACTIONS = [0.08, 0.28, 0.50, 0.72, 0.92]
N_CLIPS = int(sys.argv[1]) if len(sys.argv) > 1 else 24


def load_taxonomy():
    path = os.environ.get(
        "TAXONOMY_FILE",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "taxonomy.json"))
    with open(path) as f:
        cfg = json.load(f)
    return set(cfg["tags"]), set(cfg.get("exclude_acts", []))


TAXONOMY, EXCLUDE_ACTS = load_taxonomy()


def candidates():
    db = sqlite3.connect(DB)
    rows = db.execute(
        "SELECT name,kind,duration,acts,intensity,source FROM pool_index"
    ).fetchall()
    out = []
    for name, kind, dur, acts, intensity, source in rows:
        act_list = [a.strip() for a in (acts or "").split(",") if a.strip()]
        if kind not in ("clip", "gif") or not act_list:
            continue
        if EXCLUDE_ACTS & set(act_list):
            continue
        if not (TAXONOMY & set(act_list)):
            continue
        if not dur or dur < 5 or dur > 1200:
            continue
        if not os.path.isfile(os.path.join(POOL, name)):
            continue
        out.append(dict(name=name, kind=kind, duration=dur,
                        acts=act_list, intensity=intensity, source=source))
    return out


def select(cands, n):
    """Greedy act-coverage selection, rarest acts first, deterministic."""
    counts = collections.Counter(a for c in cands for a in c["acts"])
    selected, covered = [], set()
    # Prefer frame-tagged (source=data) rows: labels came from looking
    # at the clip, not from the filename.
    pool = sorted(cands, key=lambda c: (c["source"] != "data", c["name"]))
    for act, _ in sorted(counts.items(), key=lambda kv: (kv[1], kv[0])):
        if len(selected) >= n:
            break
        if act in covered:
            continue
        for c in pool:
            if act in c["acts"] and c not in selected:
                selected.append(c)
                covered.update(c["acts"])
                break
    for c in pool:
        if len(selected) >= n:
            break
        if c not in selected:
            selected.append(c)
    return selected[:n]


def extract(clip, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    env = dict(os.environ)
    if FFMPEG_LIB:
        env["LD_LIBRARY_PATH"] = FFMPEG_LIB
    frames = []
    for i, frac in enumerate(FRACTIONS):
        ts = round(clip["duration"] * frac, 1)
        out = os.path.join(dest_dir, f"f{i}.jpg")
        r = subprocess.run(
            [FFMPEG, "-v", "error", "-ss", str(ts), "-i",
             os.path.join(POOL, clip["name"]), "-frames:v", "1",
             "-vf", "scale=512:-2", "-q:v", "3", "-y", out],
            capture_output=True, text=True, timeout=60, env=env)
        if (r.returncode == 0 and os.path.isfile(out)
                and os.path.getsize(out) > 1000):
            frames.append(dict(file=os.path.basename(out), timestamp=ts))
    return frames


def main():
    if os.path.isdir(OUT):
        if not os.path.exists(os.path.join(OUT, ".vision-eval-pack")):
            raise SystemExit(
                f"refusing to wipe {OUT}: no .vision-eval-pack marker; "
                "delete it manually if it is really an old pack")
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "frames"))
    open(os.path.join(OUT, ".vision-eval-pack"), "w").close()
    clips = select(candidates(), N_CLIPS)
    manifest, truth = [], []
    for i, clip in enumerate(clips, 1):
        cid = f"eval-{i:03d}"
        frames = extract(clip, os.path.join(OUT, "frames", cid))
        if len(frames) < 3:
            print(f"{cid}: only {len(frames)} frames, skipped")
            shutil.rmtree(os.path.join(OUT, "frames", cid),
                          ignore_errors=True)
            continue
        manifest.append(dict(id=cid, duration=clip["duration"],
                             frames=[dict(path=f"frames/{cid}/{f['file']}",
                                          timestamp=f["timestamp"])
                                     for f in frames]))
        truth.append(dict(id=cid, name=clip["name"], acts=clip["acts"],
                          intensity=clip["intensity"],
                          source=clip["source"],
                          duration=clip["duration"]))
        print(f"{cid}: {len(frames)} frames, acts={clip['acts']}, "
              f"intensity={clip['intensity']}, source={clip['source']}")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    truth_path = os.environ.get("EVAL_TRUTH", OUT + "-truth.json")
    with open(truth_path, "w") as f:
        json.dump(truth, f, indent=1)
    acts = collections.Counter(a for t in truth for a in t["acts"])
    print(f"\n{len(manifest)} clips, act coverage: {dict(acts.most_common())}")
    print(f"pack at {OUT} (manifest+frames -> inference host); "
          f"truth at {truth_path} (never ship it)")


if __name__ == "__main__":
    main()
