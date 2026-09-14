# LC-ACT: spatial tags, resume, standalone repo

Date: 2026-09-14
Status: approved (in-chat). Canonical model card remains `vla/MODEL.md`.

## Goal

1. Tag encoder tokens with ACT-style 2-D position and a learned camera id so the transformer is not permutation-invariant across patches/cameras.
2. Make training interruptible: atomic `last.pt` that can resume weights, optimizer, AMP scaler, and epoch.
3. Host the lab as GitHub repo `gouthamk16/lc-act`, mounted in Starscream at `vla/` as a git submodule.
4. Do **not** start a training run in this change.

## Model

After `vision_proj`, each camera sequence is:

`token + sinusoidal_2d(H, W, d_model) + camera_embed[cam]`

- `sinusoidal_2d` is deterministic (not a parameter). Frequencies follow ACT / DETR: coords `1..H` / `1..W` scaled to `[0, 2π]`, temperature 10000, y then x concatenated to `d_model`.
- Spatial token count must be a square (`8×8` for ResNet-18 at 256 px; tests may use `2×2`).
- `camera_embed`: learned `(2, d_model)`, index 0 workspace, 1 wrist.
- Language and proprio tokens get learned type tags `(2, d_model)` so they are not mixed up with vision tokens.
- Vanilla `nn.TransformerEncoder` (add tags on the tokens; do not fork DETR’s separate `pos_embed` args).
- Decoder action queries stay as they are.

Old `last.pt` without these keys **must not** load. `load_state_dict(..., strict=False)` may only omit `text.*`. Any other missing trainable key is a hard error.

The 2026-09-14 3-epoch run is architecture v0. Preserve that file as `outputs/lc_act/last_nopos_3epoch.pt` so overnight training does not overwrite it.

## Train resume

`Checkpoint` payload adds: `epoch` (next epoch index), `step` (global steps), `optimizer`, `scaler` (optional if CPU).

- Write `last.pt` atomically (`*.tmp` then replace).
- Save at epoch end, every `--save-every` steps (default 100), and after a batch if SIGINT/SIGTERM was received (set a flag; do not save inside the signal handler).
- `--resume PATH` loads weights + optimizer + scaler + epoch and continues `range(epoch, args.epochs)`. Mid-epoch resume restarts that epoch’s dataloader with the saved weights (duplicate a few batches; do not skip-by-index).
- `--max-hours 0` means no wall-clock deadline. Default remains 2. Overnight: `--max-hours 0` (or 12).
- Eval still uses `load_checkpoint` (weights + stats only). Missing optimizer is fine for eval; missing stats still refused.

## Repo

Name: **lc-act** — language-conditioned action chunking transformer; the lab’s first (and current) policy. Path in Starscream stays `vla/` (the VLA slot).

Remote: `https://github.com/gouthamk16/lc-act.git`

README: this is a research / experimentation lab for small VLAs that may later fill Starscream’s policy slot. Not the x500, not PX4, not Gazebo.

`.venv/` and `outputs/` stay gitignored. Do not push weights or videos.

Starscream records the submodule in `.gitmodules`. Local `.venv` and `outputs/` are copied back after `vla/` becomes the submodule checkout.

## Docs to update

`vla/MODEL.md`, `vla/README.md`, `docs/superpowers/specs/2026-09-14-tiny-vla-libero-design.md`, `docs/superpowers/specs/2026-09-14-lc-act-model-card.md`, Starscream `README.md`. ASCII/mermaid architecture in MODEL.md is source of truth; PNG figures stay schematic.

## Tests

- 2-D sine: shape `(1, H*W, D)`; different grid cells differ.
- Identical FakeVision zeros: workspace tokens ≠ wrist tokens after camera tags.
- Checkpoint payload round-trips epoch + optimizer.
- Loading weights missing `camera_embed` raises.
- `--max-hours 0` parses as no deadline.

No Hub, no CUDA train, no 10-episode eval in this change.
