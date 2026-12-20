# Operating ImageForge (guide for a local AI operator)

You operate ImageForge. You do **not** need to write code, edit workflows or
call ComfyUI or llama.cpp yourself: the application does all of that. Your
job is to run it, read its results and report back.

Work in the ImageForge folder (the one containing `imageforge.sh`).

## 1. Check readiness

```bash
./imageforge.sh check
```

If the last line is `Ready.`, continue. If it says `NOT READY.`, report the
`[FAIL]` lines to the user and stop. Do not restart services or edit
configuration yourself. The `runs:` line shows where run folders are kept.

## 2. Run a brief

```bash
./imageforge.sh run --brief "<the user's brief>" --json > /tmp/imageforge-result.json
```

- Add `--criterion "..."` once for each acceptance criterion the user states.
- Add `--max-iterations N` only if the user asks. The default is 3.
- If the user supplies an image to start from, add `--image <path>`.
- For a size the user asks for, add `--quality fast|standard|high`,
  `--aspect 1:1|4:3|16:9` and `--orientation landscape|portrait`. Standard
  and High take about 2 to 3 times as long per image as the default Fast.
- A run takes roughly 1.5 to 3 minutes per iteration. Do not start a second
  run while one is in progress.
- Progress is printed on stderr. The JSON result goes to stdout.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Accepted |
| 1 | Best image kept, but not accepted |
| 2 | Bad input |
| 3 | Service unavailable |
| 4 | No image produced |
| 130 | Cancelled |

## 3. Read the result

Read `/tmp/imageforge-result.json`. If it's missing, read
`<run_dir>/result.json`. Report these fields:

| Field | What to report |
| --- | --- |
| `outcome_text`, `stop_reason` | What happened |
| `best_image` | Path to the final image (`best.png`) |
| `best_score` | Score out of 10; `null` means it was not evaluated |
| `best_iteration`, `best_operation` | Which attempt it was: txt2img, img2img, or `input` (the user's own image was kept) |
| `criteria` | The acceptance criteria that were used |
| `candidates[*].evaluation.summary` | Short reasons, per attempt |
| `timings` | `total_s`, `worker_gpu_s` (ComfyUI) and `model_compute_s` (llama.cpp), in seconds |

To check progress during a run, read `state.json` in the newest folder in
the runs folder shown by `check`. Never read
`events.jsonl` or `run.log` in full; they are long. Use `tail` if necessary.

## 4. If the user wants another attempt

Run again with a clearer brief, or with explicit `--criterion` options for
the elements that were missed. Each run is independent; earlier runs are not
reused.

## Rules

- Do not edit `workflows/*.json`, `imageforge/*.py` or the settings
  (`config.json`, `./imageforge.sh setup`) unless the user explicitly asks.
- Do not install models or change the ComfyUI or llama.cpp servers.
- Do not delete run folders. Older runs' intermediate images are pruned
  automatically; do not run `./imageforge.sh cleanup --yes` unless the user
  asks. To protect a run the user wants to keep, run
  `./imageforge.sh keep <run_id>`.
- If a command fails unexpectedly, report the exact error text and stop.
