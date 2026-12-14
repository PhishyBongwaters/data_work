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
    "qwen3vl": dict(
        model=os.environ.get("QWEN3VL_MODEL_PATH", ""),
        clip=os.environ.get("QWEN3VL_CLIP_PATH", ""),
        handler="MTMDChatHandler",
    ),
    "qwen38": dict(
        model=os.environ.get("QWEN38_MODEL_PATH", ""),
        clip=os.environ.get("QWEN38_CLIP_PATH", ""),
        handler="MTMDChatHandler",
    ),
    "custom": dict(
        model=os.environ.get("VISION_MODEL_PATH", ""),
        clip=os.environ.get("VISION_CLIP_PATH", ""),
        handler=os.environ.get("VISION_HANDLER", "MTMDChatHandler"),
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

Rules: at most 3 acts, the most prominent ones only. Tag only what
is clearly visible in a frame, never what is implied by setting,
clothing, or nudity alone. Every act in "acts" needs an evidence
entry with the timestamp of a frame showing it. Set
insufficient_evidence true and acts empty if the frames show
nothing taggable. Do not invent tags outside the list. Use the
full confidence range: 0.9 or higher only when unambiguous.
{rules}"""


def load_model(name):
    from llama_cpp import Llama
    import llama_cpp.llama_chat_format as fmt
    cfg = MODELS[name]
    handler_cls = getattr(fmt, cfg["handler"])
    handler = handler_cls(clip_model_path=cfg["clip"], verbose=False)
    return Llama(model_path=cfg["model"], chat_handler=handler,
                 n_ctx=16384, n_gpu_layers=-1, seed=42, verbose=False)


NARRATIVE_PROMPT = """These frames are sampled across one clip; each
is labelled with its timestamp in seconds.

First write a specific narrative of what is visible: who is in the
frames, what each person is doing at each timestamp, concrete
physical acts and contact, clothing or nudity, setting, and camera
angle. Be concrete and literal, like an indexer describing footage
for a catalogue. Name acts plainly. Do not guess anything not
visible, and do not describe people beyond what tagging needs.

Then tag the clip using ONLY these tags: {taxonomy}

Intensity scale: {intensity_scale}

Reply with ONLY a JSON object, no other text:
{{"narrative": "<2-4 sentences, timestamped>", "acts": ["tag", ...],
"intensity": 1-5, "participants": <count of people visible>,
"confidence": 0.0-1.0, "evidence": [{{"tag": "tag",
"timestamp": <seconds>}}, ...], "insufficient_evidence": false}}

Rules: at most 3 acts, the most prominent ones only, and every act
must be supported by your narrative. Tag only what is clearly
visible in a frame, never what is implied by setting, clothing, or
nudity alone. Every act needs an evidence entry with the timestamp
of a frame showing it. Set insufficient_evidence true and acts
empty if the frames show nothing taggable. Do not invent tags
outside the list. Use the full confidence range: 0.9 or higher
only when unambiguous.
{rules}"""


def tag_clip(llm, base_dir, item, taxonomy, per_frame=False,
             narrative=False):
    if per_frame:
        return tag_clip_per_frame(llm, base_dir, item, taxonomy)
    template = NARRATIVE_PROMPT if narrative else PROMPT
    content = [{"type": "text", "text": template.format(
        taxonomy=", ".join(taxonomy["tags"]),
        intensity_scale=taxonomy["intensity_scale"],
        rules=taxonomy.get("rules", ""))}]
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
    schema = {
        "type": "object",
        "properties": {
            "acts": {"type": "array", "items": {"type": "string"}},
            "intensity": {"type": "integer"},
            "participants": {"type": "integer"},
            "confidence": {"type": "number"},
            "evidence": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "tag": {"type": "string"},
                    "timestamp": {"type": "number"}},
                "required": ["tag", "timestamp"]}},
            "insufficient_evidence": {"type": "boolean"},
        },
        "required": ["acts", "intensity", "participants",
                     "confidence", "evidence",
                     "insufficient_evidence"],
    }
    if narrative:
        schema["properties"]["narrative"] = {"type": "string"}
        schema["required"].insert(0, "narrative")
    resp = llm.create_chat_completion(
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": content}],
        temperature=0.1, max_tokens=1536 if narrative else 1024,
        response_format={"type": "json_object", "schema": schema})
    elapsed = round(time.time() - start, 1)
    raw = resp["choices"][0]["message"]["content"] or ""
    return raw, elapsed


def parse(raw, taxonomy):
    start = raw.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None
    raw_acts = data.get("acts")
    acts = [a for a in raw_acts if a in taxonomy["tags"]][:3] \
        if isinstance(raw_acts, list) else []
    data["acts"] = acts
    try:
        data["intensity"] = max(1, min(5, int(data["intensity"])))
    except (KeyError, TypeError, ValueError):
        data["intensity"] = None
    return data


def tag_clip_per_frame(llm, base_dir, item, taxonomy):
    """Tag each frame separately, then aggregate deterministically.

    Small vision models confuse multi-frame prompts; one frame per
    call is slower but each judgement is simpler and evidence
    timestamps come for free.
    """
    import time as _time
    start = _time.time()
    acts, evidence, intensities, participants, confidences = [], [], [], [], []
    counts = {}
    for frame in item["frames"]:
        single = dict(item, frames=[frame])
        raw, _ = tag_clip(llm, base_dir, single, taxonomy)
        parsed = parse(raw, taxonomy)
        if not parsed:
            continue
        for act in parsed["acts"]:
            counts[act] = counts.get(act, 0) + 1
            if act not in acts:
                acts.append(act)
                evidence.append({"tag": act,
                                 "timestamp": frame["timestamp"]})
        if parsed.get("intensity"):
            intensities.append(parsed["intensity"])
        if parsed.get("participants"):
            participants.append(parsed["participants"])
        if parsed.get("confidence") is not None:
            confidences.append(parsed["confidence"])
    acts = sorted(acts, key=lambda a: -counts[a])
    result = {
        "acts": acts[:3],
        "intensity": max(intensities) if intensities else None,
        "participants": max(participants) if participants else None,
        "confidence": (round(sum(confidences) / len(confidences), 2)
                       if confidences else None),
        "evidence": [e for e in evidence if e["tag"] in acts[:3]],
        "insufficient_evidence": not acts,
    }
    return json.dumps(result), round(_time.time() - start, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-frame", action="store_true")
    ap.add_argument("--narrative", action="store_true")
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
            try:
                raw, elapsed = tag_clip(llm, base_dir, item, taxonomy,
                                        per_frame=args.per_frame,
                                        narrative=args.narrative)
            except Exception as exc:  # one bad clip must not kill the batch
                raw, elapsed = "", 0.0
                print(f"{item['id']}: ERROR {exc}")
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

