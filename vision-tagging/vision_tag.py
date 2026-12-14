#!/usr/bin/env python3
"""Vision tagging runner.

Loads a local vision model once, tags every clip in a manifest
(frames on disk), writes one JSON object per line. Read-only: it
never writes anywhere except the --out file.

Model paths come from the environment:
  QWEN25VL_MODEL_PATH / QWEN25VL_CLIP_PATH
  QWEN35_MODEL_PATH   / QWEN35_CLIP_PATH
Taxonomy comes from --taxonomy (default taxonomy.json beside
this script); see taxonomy.example.json for the shape.
"""
import argparse
import base64
import json
import os
import re
import time

MODELS = {
    "qwen25vl": dict(
        model=os.environ.get("QWEN25VL_MODEL_PATH", ""),
        clip=os.environ.get("QWEN25VL_CLIP_PATH", ""),
        handler="Qwen25VLChatHandler",
    ),
    "qwen35": dict(
        model=os.environ.get("QWEN35_MODEL_PATH", ""),
        clip=os.environ.get("QWEN35_CLIP_PATH", ""),
        handler="MTMDChatHandler",
    ),
}

def load_taxonomy(path):
    with open(path) as f:
        return json.load(f)



PROMPT = """These frames are sampled across one clip; each is labelled
with its timestamp in seconds.

Tag the clip using ONLY these tags: {taxonomy}

Intensity scale: {intensity_scale}

Reply with ONLY a JSON object, no other text:
{{"acts": ["tag", ...], "intensity": 1-5, "participants": <count of
people visible>, "confidence": 0.0-1.0, "evidence": [{{"tag": "tag",
"timestamp": <seconds>}}, ...], "insufficient_evidence": false}}

Rules: every act in "acts" needs an evidence entry with the timestamp
of a frame showing it. Set insufficient_evidence true and acts empty
if the frames show nothing taggable. Do not invent tags outside the
list."""


def load_model(name):
    from llama_cpp import Llama
    import llama_cpp.llama_chat_format as fmt
    cfg = MODELS[name]
    handler_cls = getattr(fmt, cfg["handler"])
    handler = handler_cls(clip_model_path=cfg["clip"], verbose=False)
    return Llama(model_path=cfg["model"], chat_handler=handler,
                 n_ctx=16384, n_gpu_layers=-1, seed=42, verbose=False)


def tag_clip(llm, base_dir, item, taxonomy):
    content = [{"type": "text", "text": PROMPT.format(
        taxonomy=", ".join(taxonomy["tags"]),
        intensity_scale=taxonomy["intensity_scale"])}]
    for frame in item["frames"]:
        path = os.path.join(base_dir, frame["path"])
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        content.append({"type": "text",
                        "text": f"Frame at {frame['timestamp']}s:"})
        content.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{b64}"}})
    start = time.time()
    system = ("You tag video clips from sampled frames for a "
              "personal media library index. You report only what "
              "is visible in the frames. "
              + taxonomy.get("system_note", "")
              + " If the frames do not show a tag, you do not "
                "apply it.")
    resp = llm.create_chat_completion(
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": content}],
        temperature=0.1, max_tokens=512)
    elapsed = round(time.time() - start, 1)
    raw = resp["choices"][0]["message"]["content"] or ""
    return raw, elapsed


def parse(raw, taxonomy):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    acts = [a for a in data.get("acts", [])
            if a in taxonomy["tags"]]
    data["acts"] = acts
    try:
        data["intensity"] = max(1, min(5, int(data["intensity"])))
    except (KeyError, TypeError, ValueError):
        data["intensity"] = None
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--taxonomy", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "taxonomy.json"))
    args = ap.parse_args()

    taxonomy = load_taxonomy(args.taxonomy)
    cfg = MODELS[args.model]
    if not cfg["model"] or not cfg["clip"]:
        raise SystemExit(f"set the {args.model} model/clip path "
                         "environment variables first")
    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    with open(args.manifest) as f:
        manifest = json.load(f)
    if args.limit:
        manifest = manifest[:args.limit]

    print(f"loading {args.model} ...", flush=True)
    t0 = time.time()
    llm = load_model(args.model)
    print(f"loaded in {time.time() - t0:.0f}s, tagging "
          f"{len(manifest)} clips", flush=True)

    with open(args.out, "w") as out:
        for item in manifest:
            raw, elapsed = tag_clip(llm, base_dir, item, taxonomy)
            parsed = parse(raw, taxonomy)
            row = dict(id=item["id"], model=args.model,
                       seconds=elapsed, result=parsed,
                       raw=None if parsed else raw[:1000])
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{item['id']}: {elapsed}s "
                  f"{parsed['acts'] if parsed else 'UNPARSEABLE'}",
                  flush=True)


if __name__ == "__main__":
    main()
