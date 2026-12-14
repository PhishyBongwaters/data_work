# Code review — vision-tagging

Review by Freebuff (DeepSeek V4.1 Flash), verified and acted on by Data.


Scope: `vision-tagging/extract_eval.py`, `vision-tagging/vision_tag.py`,
`vision-tagging/grade.py`, `vision-tagging/SPEC.md`.
Found by reading the code only. No files were changed.

## High

1. **Ground truth is written into the pack that gets shipped to the
   inference host.** `extract_eval.py:135` writes `truth.json` into `OUT`,
   the same directory that holds `manifest.json` (`extract_eval.py:133`) and
   `frames/` (`extract_eval.py:114`). The module docstring
   (`extract_eval.py:3-6`) and `SPEC.md` ("the eval pack is anonymized (no
   filenames or labels reach the model)") require truth to stay on the pool
   host, and `extract_eval.py:139-140` prints "manifest+frames -> inference
   host; truth.json stays here" — which is false, it is in that folder.
   Filenames leak too (`truth.json` stores `name`).
   *Fix:* write `truth.json` outside `OUT` (for example
   `os.environ.get("EVAL_TRUTH", OUT + "-truth")`) and keep `OUT` anonymous.

2. **`main()` deletes an existing directory it does not own.**
   `extract_eval.py:112-113` runs `shutil.rmtree(OUT)` on whatever
   `EVAL_OUT` (default `~/vision-eval`) points at, with no marker check. A
   typo such as `EVAL_OUT=~` or a shared path destroys unrelated data, and
   any earlier graded truth is lost without a prompt.
   *Fix:* only wipe the directory if it contains a marker file this script
   created, and refuse otherwise.

3. **Empty `truth.json` crashes the summary.** `grade.py:56` divides
   `sum(f1s)` by `n = len(truth)` (`grade.py:53`); with an empty truth list
   this raises `ZeroDivisionError` after all lines are printed, so the exit
   status is a failure with no metrics.
   *Fix:* guard `n` (`max(n, 1)`) or print "no truth rows" and return.

4. **Greedy JSON extraction rejects valid model output.**
   `vision_tag.py:124` uses `re.search(r"\{.*\}", raw, re.S)`. `.*` is
   greedy, so any trailing text containing `}` — or two JSON objects — makes
   the match span past the real object and `json.loads` raise
   `JSONDecodeError` (`:128-130`), and the clip is recorded as unparseable
   (`vision_tag.py:214-217`).
   *Fix:* use a non-greedy match or a brace-balancing scan
   (`r"\{.*?\}"` first, full brace scan as fallback).

## Medium

5. **Precision is charged for acts that recall is not measured on.**
   `grade.py:28` filters truth acts to the taxonomy, but `grade.py:35`
   takes `set(row["result"]["acts"])` unfiltered. An out-of-taxonomy tag
   lowers precision and F1, although the module docstring says only taxonomy
   acts count.
   *Fix:* filter `got` through the taxonomy as well.

6. **The three aggregate numbers are computed over different clip sets.**
   `grade.py:30-33` gives missing results F1 = 0 but `continue`s before
   `precisions`/`recalls` (`:40-41`), so `macro_F1` is over all clips
   (`:56`) while precision and recall are over valid clips only (`:57-58`).
   Separately, a clip whose taxonomy-filtered truth is empty always gets
   F1 = 0 even when the model also returned nothing (`:38-39`).
   *Fix:* average precision/recall over `n` with zeros for missing rows, and
   skip clips with empty `want` (report them separately).

7. **`parse()` crashes when `acts` is not a list.** `vision_tag.py:131`
   does `data.get("acts", [])`; a valid JSON body with `"acts": null` yields
   `None` and `TypeError` at the comprehension, outside any `try`, aborting
   the run. Non-list types are not rejected either.
   *Fix:* `acts = data.get("acts"); acts = acts if isinstance(acts, list) else []`.

8. **`parse()` does not enforce the rules it asks the model for.**
   The prompt requires at most 3 acts and one evidence entry per act
   (`vision_tag.py:52-56`), and the schema marks them required
   (`vision_tag.py:94-113`), but `vision_tag.py:131-133` only filters tag names. The
   per-frame path truncates to 3 (`:170-172`); the multi-frame path does
   not, so the same model is graded differently per mode.
   *Fix:* cap `acts` at 3 and drop acts with no matching `evidence` entry in
   `parse()`.

9. **One bad frame aborts the whole batch.** `vision_tag.py:81` opens each
   frame with no error handling, and the loop at `:211-219` has no
   `try` per item, while `--out` was already truncated at `vision_tag.py:210`. A missing
   or unreadable frame file ends the run and leaves a partial results file.
   *Fix:* wrap the per-item body in `try/except Exception` and write an
   error row, then continue.

10. **Success exit code does not mean the frame file exists.**
    `extract_eval.py:106` calls `os.path.getsize(out)` as soon as
    `returncode == 0`, with no `os.path.isfile` check. A zero-exit run that
    wrote no file (seek past the end when the DB duration is larger than the
    real one) raises `FileNotFoundError` and stops the whole pack build, with
    no per-frame error handling.
    *Fix:* `if r.returncode == 0 and os.path.isfile(out) and os.path.getsize(out) > 1000:`.

## Low

11. **`grade.py` looks for the taxonomy in the current directory.**
    `grade.py:17` defaults to `"taxonomy.json"` relative to the working
    directory, while `extract_eval.py:33-35` and `vision_tag.py:189-190`
    default to the script directory. Run from the repo root,
    `grade.py truth.json results.jsonl` fails with `FileNotFoundError`.
    *Fix:* default to `os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy.json")`.

12. **`--taxonomy` with no value raises `IndexError`.** `grade.py:14` reads
    `argv[i + 1]` without a length check, and `load_taxonomy` mutates
    `sys.argv` (`:15`), so the failure surfaces as a raw traceback.
    *Fix:* check `i + 1 < len(argv)` and exit with a usage message.

13. **Results file is read without closing, and one bad line kills the
    report.** `grade.py:68` builds the list from `open(path)` (handle never
    closed) and any malformed JSONL line raises `JSONDecodeError` for all
    following files.
    *Fix:* use a `with` block and skip/flag lines that fail to parse.

14. **A rerun truncates earlier results.** `vision_tag.py:210` opens
    `--out` with `"w"`; an interrupted or partial rerun destroys the
    previous JSONL, although rows are flushed one by one (`:219`).
    *Fix:* refuse an existing `--out` unless `--force` is given, or append
    with a resume check on `id`.

15. **Rebuilding a pack leaves unlisted frames on disk.**
    `extract_eval.py:119-122` writes frames for a clip and then skips it when
    fewer than 3 frames worked; the `frames/<cid>/` directory stays in `OUT`
    but appears in neither `manifest.json` nor `truth.json`, so it ships as
    an anonymous extra folder.
    *Fix:* `shutil.rmtree` the clip frame directory on skip.

16. **Import has side effects.** `extract_eval.py:28` parses
    `sys.argv[1]` and `:40` loads the taxonomy at module import, so
    importing the module (for tests or reuse) needs CLI arguments, a
    taxonomy file, and can raise `ValueError` on a non-numeric argument.
    *Fix:* move both into `main()` and read `N_CLIPS` there.

17. **DB values are used without a numeric cast.**
    `extract_eval.py:58` compares `dur` (from the untyped SQLite column,
    `:47`) with `5` and `1200`, and `:99` multiplies it. A TEXT-typed
    `duration` raises `TypeError` and stops the build.
    *Fix:* `dur = float(dur)` inside a `try/except (TypeError, ValueError)`.

18. **SPEC.md promises behaviour the scripts do not implement.**
    `SPEC.md` ("Tags are never auto-applied below a confidence threshold")
    has no counterpart — no threshold value is read anywhere in
    `vision_tag.py` or `grade.py`, and `confidence` is only stored and
    printed (`vision_tag.py:168-169`, `grade.py:51`). `SPEC.md` also names
    "a 9B vision-capable model and a dedicated 7B vision model", while
    `vision_tag.py:21-32` defines `qwen25vl` and `qwen35`.
    *Fix:* state in `SPEC.md` that gating happens outside these scripts, or
    add the threshold and the real model names to the code.
