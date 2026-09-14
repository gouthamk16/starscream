# Tiny VLA on LIBERO-Object

Date: 2026-09-14
Status: approved — LC-ACT in `vla/`. Keep `vla/MODEL.md` in sync with code.

This is a learning sandbox, not a flight stack. It lives in `vla/` (git submodule of [`gouthamk16/lc-act`](https://github.com/gouthamk16/lc-act)) and does not touch `dummy_policy`, Gazebo, or PX4.

Canonical model card: `vla/MODEL.md` (LC-ACT). Keep that file in sync with the code.

## Goal

Train a small Vision-Language-Action model we wrote ourselves, on an open dataset, and get a simulated Franka Panda to complete a pick-and-place from a language instruction.

Primary eval task: **"pick up the alphabet soup and place it in the basket"** (`libero_object` task 0).

Done means: the MuJoCo arm succeeds on that instruction in at least **2 of 10** eval episodes, and we can watch a saved rollout video. 2/10 is enough to prove the loop. Published VLAs are 90%+; we are not chasing that.

## What you will learn

The same three boxes every VLA has, including RT-2 / π0 / AeroVLA:

1. **Vision** — turn a camera image into a vector
2. **Language** — turn the instruction into a vector
3. **Action** — fuse those with robot state and emit a short sequence of motor commands

Then a closed loop: observe → act → environment steps → repeat until success or timeout.

Starscream maps 1:1 later:

```
LIBERO:     LC-ACT   →  7-D pose deltas     →  Panda (MuJoCo)
Starscream: policy   →  TrajectorySetpoint  →  PX4 (Gazebo)
```

Same slot as `HoverPolicy`. Different body.

## Out of scope

- SmolVLA, OpenVLA, π0 fine-tuning
- The x500, cameras in Gazebo, PX4 offboard
- Full LIBERO (Spatial / Goal / Long)
- Flow matching, diffusion, RL, LoRA on a VLM
- Beating published LIBERO numbers

## Assumptions

1. **Train on all 10 LIBERO-Object tasks, eval on soup first.** One task makes language a constant, so the net can ignore the instruction and still look "successful." Object suite is still small (~454 demos). If VRAM or wall-clock choke, fall back to soup-only and treat language as unused — say so in the README if we do.
2. Frozen CLIP **text** encoder; trainable shared ResNet-18 for vision (spatial map, no global pool). Not a trained VLM. Canonical details: `vla/MODEL.md`.
3. Relative 7-D actions (6-D end-effector delta + gripper), matching LeRobot LIBERO default `control_mode=relative`.
4. Two cameras (workspace + wrist). Drop the wrist camera if we OOM.
5. Isolated Python venv under `vla/`. Not the ROS 2 / colcon env.
6. WSL ceiling is **10 GB** on this ~15 GB laptop (not 16 GB). Stream data from disk; `num_workers=0` or 1.

## Hardware (blocker)

Machine: RTX 4060 Laptop **8 GB VRAM**, Windows **~15 GB RAM**. `%UserProfile%\.wslconfig` sets `memory=10GB` (a **ceiling**, not a reservation) plus `autoMemoryReclaim=gradual`.

10 GB is the raise, not 16 GB: a 16 GB cap on a 15 GB laptop is “no cap,” and a hungry train job (Linux page cache + dataloader) will grow into whatever ceiling you give it. 10 GB leaves Windows ~5 GB. Still stream from disk, `num_workers=0` or 1, batch 8. After training, `wsl --shutdown` returns the VM’s pages.

The 10 GB cap does not apply until you restart WSL (`wsl --shutdown` from PowerShell, then reopen the distro).

SmolVLA is documented at 10–16 GB **VRAM**. We are not using it. LC-ACT (ResNet-18 + frozen CLIP text + small transformer) should fit batch 8 with AMP on 8 GB VRAM.

## Data

Hub dataset: [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) (v3, **~1.9 GB**, MP4). Not `HuggingFaceVLA/libero` (~70 GB PNGs).

Schema we actually use:

| Field | Shape | Meaning |
| --- | --- | --- |
| `observation.images.image` | 256×256×3 | workspace camera |
| `observation.images.image2` | 256×256×3 | wrist camera |
| `observation.state` | 8 | eef pose + gripper |
| `action` | 7 | pose delta + gripper, ~[-1, 1] |
| `task` | str | language instruction |
| fps | 10 | |

Filter with `LeRobotDataset(..., episode_filter=...)`. Keep an episode iff its instruction matches this exact pattern (the 10 Object tasks):

```
pick up the <object> and place it in the basket
```

Do not match Spatial/Goal/Long variants ("…on the plate", "…in the drawer", two-object Long tasks). Read the instruction from episode metadata / `dataset.meta.tasks` at load time. Do not hard-code Hub `task_index` values; the combined 40-task set may not number Object as 0–9.

Action chunks via `delta_timestamps={"action": [0.0, 0.1, …, 1.5]}` (H=16 steps at 10 fps). Horizon **H = 16** (1.6 s). If LeRobot does not pad the tail, pad by repeating the final action so every sample is `(H, 7)`.

Normalize state and action with the subset’s mean/std (z-score). Store those stats next to the checkpoint so eval denormalizes the same way.

## Model

Name: **LC-ACT**. See `vla/MODEL.md`. Spatial ResNet-18 (trainable, shared, no global pool) + frozen CLIP **text** + transformer decoder with H=16 action queries. Parallel L1 on the chunk. Not CLIP-CLS-only, not a 7B VLM.

```
workspace RGB + wrist RGB → shared ResNet-18 spatial tokens
                         + 2-D sinusoidal pos + learned camera id
instruction → frozen CLIP text token + type tag
proprio 8-D → linear token + type tag
concat → encoder d=512, 8 heads, 4 layers, FFN 2048
16 queries → 1-layer decoder → (16, 7)
```

Trainable ~40–60M. CLIP text frozen. Inference: open-loop chunk, then replan. Env is 20 Hz; repeat each 10 Hz action twice.

## Training

We write the loop. We do not call `lerobot-train`.

- Loss: mean L1 on the H×7 chunk, in normalized action space. Gripper included; no extra weight until we see it fail to close.
- Optimizer: AdamW, lr `1e-4`, batch 8 (bump to 16 if VRAM allows), AMP on CUDA.
- Epochs: 20 over the Object subset, or until eval succeeds twice. Default wall-clock cap is 2 h (`--max-hours 2`). Overnight runs use `--max-hours 0` and `--resume` if interrupted.
- Augmentation: ImageNet normalize on ResNet inputs for v0. Color jitter is a later ablation.
- Checkpoint: `vla/outputs/lc_act/last.pt` (trainable weights + normalize stats + H + task list + optimizer + AMP scaler + epoch + step). Atomic replace. `--resume` continues. `--max-hours 0` disables the wall-clock cap.
- Log: epoch, train L1, samples/s. stdout is enough; wandb optional and off by default.

## Eval

LeRobot `LiberoEnv`:

- `task="libero_object"`
- `task_ids=[0]` for the soup run
- `control_mode="relative"`
- `obs_type="pixels_agent_pos"`
- `episode_length=280`
- `MUJOCO_GL=egl`
- batch size 1 (EGL envs eat VRAM)

Protocol: 10 episodes, seed fixed in the README. Count `is_success`. Save mp4 of episode 0 whether it succeeds or not.

Stretch (not required for "done"): after soup works, run task 1 (cream cheese) with the same checkpoint. If soup works and cream cheese is 0/10, the net is probably ignoring language — that is a useful failure.

## Layout

```
vla/
  MODEL.md               LC-ACT card; update when the code changes
  README.md              how to run; the observe→act loop
  requirements.txt
  lc_act/
    __init__.py
    model.py             LcAct, ResNet spatial, frozen CLIP text
    data.py              Object-suite loader + chunks
    train.py             CLI train
    eval.py              CLI eval + video
    normalize.py         re-export NormalizeStats
    types.py
    obs.py
  tests/
    test_model.py        output shape (B, H, 7); CLIP frozen; ResNet not required
    test_data.py         Object-instruction filter; chunk length H
```

No ROS package. Files stay under ~300 lines. Functions under ~30 lines. Typed models at module boundaries. CLIP import may stay inside `model.py` if it measurably slows CLI `--help`. Do not overwrite `vla/MODEL.md` with a stub.

## Errors

- Dataset download / missing video backend: fail with the Hub id and `pip install av`. Prefer LeRobot's **pyav** backend on WSL (`av` is the PyPI name); do not require torchcodec. Do not swallow Hub errors.
- CUDA OOM: catch, print "drop batch to 4 or drop wrist camera", exit non-zero.
- MuJoCo/EGL fail: print `MUJOCO_GL=egl` then `osmesa` fallback. Do not hang.
- Checkpoint missing stats: refuse to eval.

## Tests (before a long train)

1. `LcAct` forward: dummy image/text/state → `(B, H, 7)`; CLIP text params `requires_grad` is false. Tests inject a fake vision/text encoder (no Hub download).
2. Data filter: a fixture of mixed task strings keeps only Object-style pick-and-place.
3. Chunk helper: a 3-step episode with H=16 pads to 16 and does not index-error.

Then a real train + 10-episode eval. Tests do not download the 1.9 GB dataset.

## Task 7 measured run

On 2026-09-14, the first CUDA run used batch 8 with both cameras and reached
epochs 0–2 before the two-hour cap. The checkpoint contains 28,541,409
trainable parameters. Evaluation produced `successes=0/10`; the saved video
`vla/outputs/lc_act/soup_ep0.mp4` is readable. The 2/10 done bar was not met,
so this spec remains approved pending a human decision about more training.

## Mapping back to Starscream (later, not this spec)

When this loop works, the drone version is: same LC-ACT shape, different action dim (3-D position or velocity setpoint), different env (Gazebo camera + PX4). Do not start that until soup lands in the basket on video.
