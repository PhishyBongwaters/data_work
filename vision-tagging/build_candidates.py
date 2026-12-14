#!/usr/bin/env python3
"""Build a candidate-tagging pack from the pool.

Selects auto-tagged (filename-keyword) clips, extracts frames, and
writes an anonymized manifest for the inference host. The
id->filename mapping stays on this host; only manifest+frames ship.

Environment:
  MEDIA_POOL       directory holding pool files
  MEDIA_POOL_DB    sqlite db with pool_index(name,kind,duration,acts,
                   intensity,source)
  FFMPEG_BIN       ffmpeg executable
  FFMPEG_LIB_DIR   optional LD_LIBRARY_PATH for ffmpeg
  CAND_OUT         output pack directory
  CAND_N           number of clips (default 24)
  CAND_MAX_ACTS    only clips with at most this many current acts
                   (default 1)
"""
import json
import os
import random
import shutil
import sqlite3
import subprocess

POOL = os.environ.get("MEDIA_POOL", os.path.expanduser("~/media-pool"))
DB = os.environ.get("MEDIA_POOL_DB", os.path.expanduser("~/pool.db"))
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
OUT = os.environ.get("CAND_OUT", os.path.expanduser("~/candidate-pack"))
N = int(os.environ.get("CAND_N", "24"))
MAX_ACTS = int(os.environ.get("CAND_MAX_ACTS", "1"))
FRACTIONS = [0.08, 0.28, 0.50, 0.72, 0.92]


def candidates():
    db = sqlite3.connect(DB)
    rows = db.execute(
        "select name, duration, acts, intensity from pool_index "
        "where source='auto' and kind='clip' order by name").fetchall()
    picked = []
    for name, dur, acts, intensity in rows:
        act_list = [a for a in (acts or "").split(",") if a.strip()]
        if len(act_list) > MAX_ACTS:
            continue
        if not dur or not (5 <= float(dur) <= 1200):
            continue
        if not os.path.isfile(os.path.join(POOL, name)):
            continue
        picked.append(dict(name=name, duration=float(dur),
                           acts=act_list, intensity=intensity))
    random.Random(20261214).shuffle(picked)
    return picked[:N]


def extract(clip, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    lib = os.environ.get("FFMPEG_LIB_DIR")
    if lib:
        env["LD_LIBRARY_PATH"] = lib
    frames = []
    for i, frac in enumerate(FRACTIONS):
        ts = round(clip["duration"] * frac, 1)
        fname = f"f{i}.jpg"
        out = os.path.join(out_dir, fname)
        r = subprocess.run(
            [FFMPEG, "-v", "error", "-ss", str(ts), "-i",
             os.path.join(POOL, clip["name"]), "-frames:v", "1",
             "-vf", "scale=512:-2", "-q:v", "3", "-y", out],
            capture_output=True, env=env, timeout=120)
        if (r.returncode == 0 and os.path.isfile(out)
                and os.path.getsize(out) > 1000):
            frames.append(dict(file=fname, timestamp=ts))
    return frames


def main():
    if os.path.isdir(OUT):
        if not os.path.exists(os.path.join(OUT, ".candidate-pack")):
            raise SystemExit(f"refusing to wipe {OUT}: no marker")
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "frames"))
    open(os.path.join(OUT, ".candidate-pack"), "w").close()
    manifest, mapping = [], []
    for i, clip in enumerate(candidates(), 1):
        cid = f"cand-{i:03d}"
        frames = extract(clip, os.path.join(OUT, "frames", cid))
        if len(frames) < 3:
            print(f"{cid}: only {len(frames)} frames, skipped")
            shutil.rmtree(os.path.join(OUT, "frames", cid),
                          ignore_errors=True)
            continue
        manifest.append(dict(
            id=cid, duration=clip["duration"],
            frames=[dict(path=f"frames/{cid}/{f['file']}",
                         timestamp=f["timestamp"]) for f in frames]))
        mapping.append(dict(id=cid, name=clip["name"],
                            current_acts=clip["acts"],
                            current_intensity=clip["intensity"]))
        print(f"{cid}: {clip['name']} current={clip['acts']}")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    mapping_path = OUT + "-mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(mapping, f, indent=1)
    print(f"pack at {OUT} ({len(manifest)} clips); "
          f"mapping at {mapping_path} (never ship it)")


if __name__ == "__main__":
    main()
