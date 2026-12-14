# Local subagent — scope spec

Status: scope confirmed 2026-12-14. Vision tagging builds first,
text subagent second.

## Framing

- Sits beside existing infrastructure; it does not replace the
  context harness or the watchers. The harness is the engine for
  the text subagent; the vision runner is a small standalone script.
- Audience: one user and their assistant. Not a shared service.
- Credential model: no new credentials, no cloud or API keys.
  The assistant reaches the GPU workstation over an existing SSH
  key; models run locally there. Hostnames, paths, and taxonomies
  are local configuration, never committed.

## Text subagent (second)

- On-demand, not always-on: invoked over SSH with a bounded task,
  structured result out, hard timeout and token cap.
- Permissions: read-only in named directories, write only to its
  own scratch. No shell tool, no network tool, no pushes, sends,
  or spending.
- First job family: code/log search and summary with file:line
  evidence pointers.
- Model choice by bake-off on an eval pack, not by guess:
  a 30B-A3B instruct model vs a 35B-A3B vs a 9B speed control,
  all already downloaded on the workstation. Evidence accuracy
  first, latency second. If none pass, nothing ships.

## Vision tagging (first)

A local vision model takes the first pass at tagging video clips
from sampled frames; the assistant verifies.

- Candidates already on the workstation: a 9B vision-capable model
  and a dedicated 7B vision model, both with mmproj projectors,
  both fitting fully in 16 GB VRAM.
- Frames sampled across the full clip duration — scene-defining
  action often lands late, so two frames are not enough.
- Structured output only: tags from a local taxonomy file,
  intensity 1-5, participant count, confidence, and the timestamp
  of the frame each tag rests on.
- Ground truth already exists: a hand-tagged library. The eval
  pack is anonymized (no filenames or labels reach the model),
  graded against those labels, and human corrections always
  supersede model output.
- Tags are never auto-applied below a confidence threshold.
  Low-confidence clips go back to the assistant to read the
  frames directly; accepted tags are spot-checked every batch.
- Only visually decidable tags are the model's job. Age,
  relationship, and identity are never guessed.

## Training

"Training" means prompt + worked examples + an eval pack the
assistant authors and grades. No fine-tuning in v1. Eval pass bar
before any real task: correct tags with frame-timestamp evidence,
zero invented tags, and "insufficient evidence" instead of a
guess. Failures become new eval cases.

## Verification

Every subagent result is checked against the source before use.
A subagent result is never a checked finding by itself.

## Non-goals for v1

LoRA/fine-tuning, always-on service, write access beyond scratch,
autonomous or scheduled runs, arbitrary shell, network access.
