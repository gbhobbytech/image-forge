# Changelog

## 0.5.0

- **Open-source release** under the MIT License.
- **App icon.** The window has an icon, and on Linux
  `imageforge.sh install-desktop` adds ImageForge to the application menu
  so docks show it as well. `imageforge/assets/` holds the SVG source, the
  rendered PNGs and a Windows `.ico` for app bundles
  (`tools/render_icons.py` re-renders them).
- **Setup wizard.**
  - On first launch, the GUI asks where llama.cpp and ComfyUI run (this
    computer, or other computers), tests both addresses, checks that the
    SDXL checkpoint is installed, and saves the answers. Reopen it with
    **Settings…**.
  - `imageforge.sh setup` asks the same questions in a terminal.
  - Running both servers on one computer is supported, with one shared GPU
    or one GPU each.
- **Computer names** are optional. Without a name, a computer is shown as
  "This computer" or by its address.
- **Per-user settings and runs.** Settings are kept in the user's config
  folder (`~/.config/imageforge` on Linux) and runs in the user's data
  folder, so the program folder can be read-only. An existing program-folder
  `config.json` is copied over once and its runs stay where they are.
  `check` shows both locations.
- **Unload ComfyUI's models after each image** (`comfy.free_memory_after_job`)
  frees VRAM between images when ComfyUI shares a GPU.
- **Defaults** no longer assume a particular network: both services default
  to `127.0.0.1`.
- **Renamed workflows.** The bundled templates are now `sdxl_base_txt2img`
  and `sdxl_base_img2img`; the old names in existing settings still work.
  Templates converted with `convert-workflow` go to the per-user
  `workflows/` folder, which is loaded automatically.

## 0.4.0

- **Image size.**
  - Quality (Fast, Standard, High), aspect ratio (1:1, 4:3, 16:9) and
    orientation presets, set with three snapping sliders in the GUI or
    `--quality`, `--aspect` and `--orientation` on the command line.
  - Standard uses SDXL's native resolutions. Timings were measured on
    an RTX 2060 Super.
- **Starting image.**
  - Start from your own image with **Start from image…** or `--image`.
  - It is fitted to the nearest preset, shown to the planner, and
    evaluated as baseline attempt 0. Only a better generated image
    replaces it.
- **Live progress.**
  - Model responses are streamed. A status strip shows iteration
    segments, the current step, tokens and tokens per second.
  - A Live tab shows the model's reasoning as it's written, and each
    request's reasoning is saved under `reasoning/`.
  - Stop now interrupts a model request mid-answer.
- **Fixes.**
  - The Seed mode drop-down is now a snapping slider (Unique, Fixed,
    Reuse best). On COSMIC and some other Wayland desktops, Tk drop-down
    lists open at the top-left of the screen.
  - Enlighten UI is re-vendored at `0f33387`, which applies the same fix
    to the Appearance dialog's Theme selector (radio buttons).

## 0.3.0

- **Storage cleanup.**
  - Intermediate iteration images of finished runs older than 14 days are
    pruned automatically after each run (configurable in `storage`).
    `best.png` and all records are kept.
  - New commands: `cleanup` (preview by default, `--yes` to delete,
    `--delete-runs` for whole folders) and `keep`.
  - The GUI gains a Storage dialog and a "Keep this run" checkbox.
  - `best.png` is now a hard link rather than a copy.
- **Timing breakdown.**
  - The final message, `result.json` and `state.json` report total time,
    the worker's GPU time (ComfyUI execution), queue wait, and the
    controller's GPU time (llama.cpp server compute, per role).
  - Machine display names are configurable (`machines`).

## 0.2.0

- Verified SDXL base txt2img/img2img templates (named `morks_sdxl_*` until 0.5).
- Autonomous plan, generate, evaluate, compare and refine loop with
  safeguards.
- Explicit seed management, duplicate-image detection, capability-based
  workflow registry, and the Enlighten UI interface.
