# <img src="imageforge/assets/icon-128.png" alt="" width="48" align="top"> ImageForge

Autonomous, entirely local image generation, evaluation and iterative
refinement. You describe what you want. ImageForge plans it, generates
images with ComfyUI, has a local vision model judge each one against your
brief, and keeps refining until an image is good enough or the limits are
reached.

![ImageForge after an accepted run: the brief and settings on the left, the latest and best candidates, and the per-attempt progress table](docs/screenshot-main.png)

| Role | Service | What it does |
| --- | --- | --- |
| Controller | llama.cpp server with a vision model | Interprets the brief, sets acceptance criteria, writes prompts, evaluates images, compares candidates, chooses the next step |
| Worker | ComfyUI | Generates the images (SDXL text-to-image and image-to-image) |

Both can run on the computer you run ImageForge on, or on other computers
on your network. One shared GPU works; so do two GPUs in one computer or two
separate computers (see [Running the servers](#running-the-servers)).

Python handles everything deterministic: API calls, workflow templates and
parameter substitution, uploads and downloads, job monitoring, timeouts,
seeds, iteration and failure limits, duplicate detection, best-candidate
retention, files and logs. The model handles only judgement. It never
writes code or builds ComfyUI node graphs.

## Requirements

- **Python 3.10 or later** with `requests`
  (`pip install -r requirements.txt`, or `sudo apt install python3-requests`).
- **Tk** for the graphical interface. It comes with Python on Windows and
  macOS; on Debian/Ubuntu: `sudo apt install python3-tk`.
- **Optional: Pillow** (`python3-pil`) for faster pixel hashing and for
  JPEG/WebP starting images. ImageForge falls back to the standard library
  without it.
- **A llama.cpp server** (`llama-server`) running a **vision** model, loaded
  together with its `--mmproj` projector file, with a context of 16K tokens
  or more.
- **ComfyUI** with the SDXL base checkpoint `sd_xl_base_1.0.safetensors` in
  `ComfyUI/models/checkpoints/`. It is published by Stability AI on Hugging
  Face under the CreativeML Open RAIL++-M license; download it yourself, it
  is not included here.

Enlighten UI, used by the interface, is vendored (pinned commit, see
`imageforge/_vendor/enlighten_ui.toml`). Nothing else needs installing.

## Getting started

```bash
git clone https://github.com/gbhobbytech/image-forge.git
cd image-forge
pip install -r requirements.txt     # or the apt packages above
./imageforge.sh gui
```

On first launch a **setup wizard** asks:

1. **Where the servers run:** both on this computer, or on other computers.
   For one computer it also asks whether they share one GPU or have one each.
2. **Their addresses:** an IP such as `192.168.1.20` is enough. Ports 8080
   (llama.cpp) and 8188 (ComfyUI) are assumed. Each address is tested
   straight away: the model and whether it accepts images, the ComfyUI GPU
   and free VRAM, and whether the SDXL checkpoint the workflows need is
   installed.
3. **Names and storage:** optional names for the two computers (left blank,
   they are shown as "This computer" or by their address), the folder for
   runs, and whether to unload ComfyUI's models after each image.

![The setup wizard's connection step, with both servers tested](docs/screenshot-setup.png)

Change these later with **Settings…** in the main window. Without a display,
use the same questions in the terminal:

```bash
./imageforge.sh setup
./imageforge.sh check        # confirms both services and the workflows
```

On Windows, run `python -m imageforge gui` (and so on) from the project
folder instead of `./imageforge.sh`.

**Linux application menu.** `./imageforge.sh install-desktop` adds
ImageForge to your application menu with its icon, so docks and task bars
show the right icon too. It writes only to `~/.local/share` (a launcher in
`applications/` and the icon in `icons/hicolor/`); `--remove` takes it out
again. Run it again if you move the project folder.

## Running the servers

Start llama.cpp with a vision model and its projector, for example:

```bash
llama-server -m vision-model.gguf --mmproj mmproj.gguf -c 16384 --port 8080
python main.py --port 8188           # in the ComfyUI folder
```

- **One computer, one GPU.** Both keep their models in VRAM, and
  ImageForge never asks both to compute at once. Start llama.cpp first: it
  reserves its memory at startup, and ComfyUI uses what is left, moving
  parts of SDXL to system RAM if needed (slower, but it works). As a rough
  guide, a quantised 7–8B vision model needs 6–8 GB and SDXL 7–9 GB, so 16 GB
  or more is comfortable. Turning on **Unload ComfyUI's models after each
  image** frees ComfyUI's VRAM between images, at the cost of reloading the
  model each time.
- **One computer, two GPUs.** Pin each server to its own GPU, for example
  `CUDA_VISIBLE_DEVICES=0 llama-server …` and `python main.py
  --cuda-device 1`. `./imageforge.sh check` shows which GPU ComfyUI uses.
- **Two computers.** Make the remote server listen on the network:
  `llama-server … --host 0.0.0.0` or `python main.py --listen 0.0.0.0`.
  Neither server has authentication, so only do this on a network you trust.

## Running

```bash
./imageforge.sh gui                                   # graphical interface
./imageforge.sh check                                 # services + workflows
./imageforge.sh run --brief "A lighthouse at dusk, painterly"
./imageforge.sh run --brief-file briefs/test-1.txt --max-iterations 3
```

`./imageforge.sh` is a small wrapper around `python3 -m imageforge`, which
works the same way. The original form `python3 -m imageforge --brief-file F
[--single]` still works.

Useful `run` options:

| Option | Meaning |
| --- | --- |
| `--criterion "..."` (repeatable) or `--criteria-file F` | Fix the acceptance criteria. Otherwise the model proposes 3 to 6. |
| `--prompt "..."` | Use your own initial SDXL prompt. |
| `--image PATH` | Start from your own image. It is evaluated first as the baseline, attempt 0. |
| `--quality fast\|standard\|high`, `--aspect 1:1\|4:3\|16:9`, `--orientation landscape\|portrait` | Image size, described below. |
| `--max-iterations N` | Counted generation attempts. The default is 3. |
| `--accept-score X` | Minimum overall score for acceptance. The default is 8.0. |
| `--single` | One generate-and-evaluate cycle. |
| `--json` | Print the result as JSON on stdout. Progress still goes to stderr. |

`run` exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Accepted |
| 1 | Finished with a best image, but not accepted |
| 2 | Usage or config error |
| 3 | ComfyUI, llama.cpp or the workflows are unavailable |
| 4 | No image produced |
| 130 | Cancelled |

Press Ctrl+C once to cancel after the current step. Only ImageForge's own
ComfyUI job is interrupted.

`OPERATING.md` is a guide for letting a local AI agent run ImageForge on
your behalf.

## Image size

Size is set by quality, aspect ratio and orientation, either with three
sliders in the GUI or with `generation.quality`, `aspect` and `orientation`
in config. Portrait swaps the dimensions, and 1:1 ignores orientation.

| Quality | 1:1 | 4:3 | 16:9 | Time per image (RTX 2060 Super 8 GB, 24 steps) |
|---|---|---|---|---|
| Fast | 768 × 768 | 896 × 672 | 1024 × 576 | ~10 s |
| Standard (SDXL native) | 1024 × 1024 | 1152 × 896 | 1344 × 768 | ~17–19 s |
| High | 1216 × 1216 | 1344 × 1024 | 1600 × 896 | ~25–37 s |

- **One size per run:** every image in a run, img2img included, uses the
  same size.
- **Explicit override:** `generation.width` and `height` override the
  preset.
- **Evaluation:** images larger than `llama.max_image_side` (1024) are
  scaled down locally before they're sent to the model.

## Starting from your own image

Choose **Start from image…** in the GUI's Current candidate panel, or pass
`--image PATH` on the command line.

1. **Fitted:** the image is fitted to the nearest preset at the chosen
   quality (aspect and orientation follow the image), using a centre crop
   and resize. It is saved as `input.png`.
2. **Planned:** the planner sees the image.
3. **Evaluated as attempt 0:** the image becomes the baseline best. If it
   already meets the criteria, the run is accepted without generating
   anything.
4. **Refined:** otherwise the normal loop refines it, using img2img on it
   or a fresh txt2img. A generated image replaces it only if it is judged
   better.

Attempt 0 doesn't count as an iteration, and `input.png` is never pruned.
JPEG, WebP and similar formats need Pillow.

## Live progress

- **Status strip:** under the phase heading. It shows one segment per
  iteration, the current step with its elapsed time, and, during model
  requests, a live token count and tokens per second.
- **Live tab:** streams the model's reasoning and answers as they're
  produced.
- **Saved reasoning:** every request's full reasoning is kept in
  `<run folder>/reasoning/`, for example `03-evaluate-attempt01.txt`.
- **Faster Stop:** with streaming, Stop also interrupts a model request
  mid-answer, because llama.cpp stops generating when the connection
  closes.
- **Fallback:** set `llama.stream` to `false` to turn streaming off. It
  falls back automatically if the server doesn't stream.

## How a run works

1. **Plan.** The model interprets the brief and returns acceptance criteria,
   a positive prompt and a negative prompt.
2. **Generate.** The `txt2img` template is filled in and validated against
   the worker's live node and model inventory, then submitted, monitored and
   retrieved.
3. **Evaluate.** The image, the brief and the criteria are sent to the vision
   model. It returns structured JSON:
   - which criteria are met
   - integer scores for brief adherence, composition, consistency and image
     quality
   - defects with a severity
   - a verdict

   Python computes the overall score.
4. **Compare.** A new candidate replaces the best only if it is clearly
   better. A score gap of at least 1.5 decides directly. A smaller gap is
   settled by a side-by-side comparison with the image order randomised. A
   tie keeps the existing best. Newer is never assumed better.
5. **Accept or refine.** The best image is accepted when every criterion is
   met, there are no major or critical defects, the verdict is "accept" and
   the score is at least `accept_score`. Otherwise the model chooses:
   - `txt2img`: a fresh image
   - `img2img`: repaint the **best** image, with denoise clamped to
     0.25-0.7
   - `stop`: no meaningful improvement is expected
6. **Finish.** The run stops when the image is accepted, the limits are
   reached, the model stops, or it fails safely. `best.png` always holds the
   best image.

### Safeguards

- **Iteration limit:** the default of 3 counts generation attempts,
  including failed ones.
- **Failures:** a consecutive-failure limit (default 2) covers generation and
  evaluation failures. A run never crashes, even when every attempt fails.
- **Invalid model output:** replies are schema-constrained, parsed
  defensively, retried once, and validated and normalised in Python. If
  planning fails, the brief is used as the prompt. If refinement fails, a
  seed variation of the best image is generated.
- **Repetitive prompts:** a refined prompt that is at least 90% similar to
  an earlier one is asked for again once. Repeated stalling stops the run.
- **Repeated parameters:** parameters that already produced an image are
  never resubmitted.
- **Seeds:** every candidate gets an explicit, unique integer seed by
  default. ComfyUI frontend randomisation isn't involved. The seed is
  recorded and confirmed from the PNG metadata ComfyUI embeds.
  `generation.seed_mode` can be `unique`, `fixed` (controlled prompt
  experiments) or `reuse_best`.
- **Duplicate images:** outputs with identical decoded pixels, for example a
  cached result, are detected, not evaluated and not counted as candidates.
  They are bounded by `loop.max_duplicate_retries`. ComfyUI's execution
  cache stays enabled.

### Context use

Every model request is stateless and small. It carries the brief (clipped at
3,000 characters), the criteria, at most one or two images and a short
summary. Refinement sees the best image's evaluation, the latest attempt and
at most four earlier prompts. No conversation history accumulates, so 16K or
32K contexts are enough. The run's state lives in files, not in the model.

## Where settings and runs are stored

Nothing is written to the program folder, so ImageForge also works from a
read-only install.

| | Linux | macOS | Windows |
| --- | --- | --- | --- |
| Settings (`config.json`, extra `workflows/`) | `~/.config/imageforge` | `~/Library/Application Support/ImageForge` | `%APPDATA%\ImageForge` |
| Runs (default) | `~/.local/share/imageforge/runs` | `~/Library/Application Support/ImageForge/runs` | `%LOCALAPPDATA%\ImageForge\runs` |

`./imageforge.sh check` prints both locations. `XDG_CONFIG_HOME` and
`XDG_DATA_HOME` are respected, and `IMAGEFORGE_CONFIG_DIR` and
`IMAGEFORGE_DATA_DIR` override them (for portable installs). `--config FILE`
uses another settings file.

**Upgrading from 0.4 or earlier:** a `config.json` in the program folder is
copied to the settings folder on first start, and its runs stay in the
program folder's `runs/`.

## Storage and cleanup

Each generated image is about 1 MB, so runs build up quickly.

- **Automatic pruning:** this is on by default (`storage.auto_prune`). After
  each run, the non-best iteration images (`iterNN.png`) of finished runs
  older than `storage.prune_after_days` (default 14) are deleted.
  `best.png`, prompts, evaluations, workflows and logs are always kept, so
  a pruned run stays fully documented. Each pruning is recorded in the run's
  `pruned.json`.
- **Never pruned:**
  - runs marked Keep (a `.keep` file), set with `./imageforge.sh keep RUN_ID`
    or the GUI's "Keep this run" checkbox
  - unfinished runs
  - runs without a best image
- **Manual cleanup:**

  ```bash
  ./imageforge.sh cleanup                         # usage + preview
  ./imageforge.sh cleanup --older-than 7 --yes    # prune intermediate images
  ./imageforge.sh cleanup --older-than 60 --delete-runs --yes   # whole runs
  ```

  Nothing is deleted without `--yes`. In the GUI, use **Storage…**, which
  shows a preview and asks for confirmation.
- `best.png` is a hard link to the best iteration image rather than a second
  copy.

Files ComfyUI keeps in its own `output/imageforge/` and `input/imageforge/`
folders are **not** removed: ComfyUI's API cannot delete files, so clean
those up on the worker itself if needed.

## Timing

The final message, `result.json` and `state.json` include a breakdown of
where the time went:

- **Total:** wall-clock time for the run.
- **Worker GPU:** ComfyUI's own execution time per job. Queue wait is
  reported separately when it is at least 1 s.
- **Controller GPU:** llama.cpp's server-reported compute time (prompt
  processing plus generation), broken down by role: plan, evaluate, compare
  and refine. Servers that don't report timings fall back to wall time.

The computers are labelled with the names from setup (`machines.controller`
and `machines.worker`), or by their address when no name is set.

## Run folder

| File | Contents |
| --- | --- |
| `brief.txt`, `plan.json` | Brief, interpretation, criteria, initial prompts |
| `input.png` | Your starting image, fitted to the run size (if used) |
| `reasoning/` | The model's reasoning for each request |
| `iterNN.png`, `iterNN.workflow.json`, `iterNN.json` | Each image, the exact API workflow submitted, and its record: seed, timings, evaluation, comparison decision |
| `best.png` | The best candidate |
| `state.json` | Current state, updated after every step |
| `result.json` | Final outcome, best candidate, timings and every attempt |
| `pruned.json`, `.keep` | Cleanup record, if pruned; protection marker |
| `events.jsonl`, `run.log` | Event stream and full log |

## Workflows

The manually verified SDXL canvas workflows are kept in
`workflows/source/`. ComfyUI **canvas** JSON (nodes, links, positions) can't
be executed, so it is converted once into **templates** containing:

- the executable **API** graph
- named parameters mapped to node inputs (prompts, seed, size, steps, CFG,
  sampler, scheduler, denoise, source image, filename prefix)
- the declared capabilities, required inputs and required models

```bash
./imageforge.sh workflows                     # list templates
./imageforge.sh convert-workflow my_canvas.json \
    --kind txt2img --name my_txt2img --model-family sdxl
```

Conversion maps widget values using the worker's own node definitions,
follows links from the sampler to find each parameter, and validates
everything against the live node and model inventory. Model filenames are
taken only from the verified workflow. Converted templates are written to
the `workflows/` folder in your settings folder (or `--out`).

**Capabilities and the registry.** The bundled templates, every
`*.template.json` in the per-user `workflows/` folder, and any extra
`workflows.paths` are loaded into a registry. Templates declare
capabilities: `txt2img`, `img2img`, and the reserved `inpaint` (masked
editing) and `outpaint` (canvas expansion). Each capability declares whether
it needs a source image or a mask, and which parameters it requires. These
are enforced when the template loads.

The orchestrator asks the registry for a template by *operation*, never by
model, so the model family is informational only. Templates that fail
validation on the worker are excluded with a warning. Image and mask inputs
are passed as generic references (`candidate:N` or `file:PATH`), so masks and
canvas expansion can be added later without restructuring.

At present the loop offers only `txt2img` and `img2img`
(`ORCHESTRATED_OPERATIONS` in `orchestrator.py`).

## Configuration

The setup wizard writes the settings it asks about. Everything else can be
added to the same `config.json` by hand. All keys are optional and default
to the values in `imageforge/config.py`. Notable ones:

| Key | Default | Purpose |
| --- | --- | --- |
| `llama.url`, `comfy.url` | `http://127.0.0.1:8080/v1`, `http://127.0.0.1:8188` | Service addresses (set by setup). |
| `machines.controller`, `machines.worker` | `null` | Display names. `null` shows "This computer" or the address. |
| `comfy.free_memory_after_job` | `false` | Unload ComfyUI's models after each image (ComfyUI's `/free`). |
| `output_dir` | `null` | Run folder. `null` is the per-user default above. |
| `llama.thinking` | `null` | `false` disables reasoning. Evaluation is much faster, but more lenient. |
| `llama.max_tokens` | 3072 | Includes reasoning tokens. |
| `llama.stream` | `true` | Live reasoning display, prompt cancellation, saved reasoning. |
| `generation.quality`, `aspect`, `orientation` | `fast`, `1:1`, `landscape` | Size preset, described above. |
| `generation.width`, `height` | `null` | Explicit size that overrides the preset. |
| `generation.steps`, `cfg` | `null` | Keep the verified template values: 24 steps, CFG 6.5. |
| `generation.seed`, `seed_mode` | | Seed policy, described above. |
| `storage.auto_prune`, `prune_after_days` | `true`, 14 | Automatic pruning, described above. |
| `workflows.paths` | `[]` | Extra template files or folders. |
| `loop.max_iterations` | 3 | |
| `loop.accept_score` | 8.0 | |
| `loop.max_consecutive_failures` | 2 | |
| `loop.max_duplicate_retries` | 2 | |
| `loop.pairwise_compare`, `compare_margin`, `min_improvement` | | Replacement rule for the best candidate. |
| `scoring.*` | | Sub-score weights and defect and criterion penalties. |

## Tests

```bash
python3 -m unittest discover -s tests -t .
```

The tests use only the standard library and fakes, with no network and
without touching your settings or runs. They cover:
- workflow conversion and validation, and the registry
- structured-response parsing
- the orchestrator's limits and safeguards
- seed policy and duplicate detection
- the ComfyUI client against a local stub server
- config, per-user settings, migration and the CLI
- setup: address handling, connection reports, the terminal questions and
  the wizard
- the GUI, by replaying events (skipped without a display)
- the integrity of the vendored Enlighten UI
- storage pruning safety rules and timing accounting

## Layout

```
imageforge/
  cli.py            command line
  gui.py            Tkinter + Enlighten UI interface
  wizard.py         setup wizard window
  onboarding.py     setup logic: addresses, connection tests, saving
  runtime.py        builds clients/registry/orchestrator from config
  config.py         defaults, merging, validation, saving, migration
  paths.py          per-user settings and data folders
  orchestrator.py   deterministic loop and safeguards
  creative.py       model roles: plan / evaluate / compare / refine
  llama_client.py   llama.cpp transport (schema-constrained JSON)
  comfy_client.py   ComfyUI transport (submit, monitor, upload, fetch)
  workflows.py      canvas -> API conversion, templates, registry
  imaging.py        decoded-pixel hashes, PNG metadata
  storage.py        run-folder usage, pruning, Keep markers
  sizes.py          image size presets
  labels.py         short GPU and model names for display
  desktop.py        window icon, Linux launcher (install-desktop)
  assets/           app icon: icon.svg, rendered PNGs, imageforge.ico
  _vendor/          pinned Enlighten UI (and its licence)
workflows/          bundled templates + source canvas JSON
tests/              unittest suite
tools/              vendor_enlighten_ui.py, render_icons.py
docs/               screenshots used in this README
```

## License

ImageForge is released under the [MIT License](LICENSE). The vendored
Enlighten UI is also MIT licensed (`imageforge/_vendor/LICENSE-enlighten-ui`).
Models you use with it, such as SDXL and your vision model, have their own
licenses.
