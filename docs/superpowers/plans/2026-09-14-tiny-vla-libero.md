# LC-ACT on LIBERO-Object Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train LC-ACT we own, on LIBERO-Object, and get the MuJoCo Panda to put the alphabet soup in the basket on at least 2 of 10 eval episodes, with a saved rollout video. Canonical card: `vla/MODEL.md` — update it if the code drifts.

**Architecture:** Shared trainable ResNet-18 (spatial map, no global pool) encodes workspace + wrist. Frozen CLIP **text** (`CLIPTextModelWithProjection`) encodes the instruction. Concatenate spatial tokens + language + proprio, run a transformer encoder (`d=512`, 8 heads, 4 layers, FFN 2048), then 16 action queries through a 1-layer decoder. Linear head → `(H, 7)`. Mean L1 on the z-scored chunk. No CVAE, no diffusion. We write the train/eval loops. LeRobot is used only as the dataset + LIBERO env, not as `lerobot-train`.

**Tech Stack:** Python 3.12, PyTorch (CUDA), torchvision ResNet-18, `transformers` CLIP text, `lerobot[libero]`, `pyav`, pytest. Isolated venv at `vla/.venv`.

**Spec:** `docs/superpowers/specs/2026-09-14-tiny-vla-libero-design.md`
**Model card:** `vla/MODEL.md`

## Global Constraints

- Do not touch `dummy_policy`, Gazebo, or PX4.
- Files under ~300 lines; functions under ~30 lines.
- Typed dataclasses at module boundaries (`Batch`, `NormalizeStats`, `Checkpoint`) — not loose dicts crossing files.
- CLIP **text** stays frozen (`requires_grad=False`). Shared ResNet-18 vision is trainable.
- Train on the 10 Object-suite instructions (`pick up the <object> and place it in the basket`). Eval first on `libero_object` task 0 (alphabet soup).
- Relative 7-D actions. Horizon H=16 at 10 Hz (dataset). Env runs at 20 Hz: repeat each action twice.
- WSL RAM ceiling is 10 GB: `num_workers=0`, batch 8, stream from disk.
- Video backend: **pyav**, not torchcodec.
- Tests must not download `lerobot/libero` (~1.9 GB), CLIP weights, or ImageNet ResNet weights. Inject fake vision/text in model tests. Do not construct `ResNetSpatial` or `ClipTextEncoder` in unit tests.
- Dataset images are 180° from the raw simulator. Flip H and W on eval images before the policy (same as LeRobot’s `LiberoProcessorStep`).
- Pack eval proprio to the dataset’s 8-D state: eef xyz (3) + axis-angle from quat (3) + gripper qpos (2).
- Use a **single** gym `LiberoEnv`, not a vector env (vector + internal reset double-counts init states).
- `LiberoEnv.step` wants a 1-D action of shape `(7,)`.
- CUDA OOM: print “drop batch to 4 or drop wrist camera” and exit non-zero.
- Checkpoint missing `NormalizeStats`: refuse to eval.
- Skip `git commit` steps unless the user asked for commits in that session.

---

### Task 1: Package scaffold + `NormalizeStats`

**Files:**
- Create: `vla/pyproject.toml`
- Create: `vla/requirements.txt`
- Create: `vla/pytest.ini`
- Create: `vla/lc_act/__init__.py`
- Create: `vla/lc_act/types.py`
- Create: `vla/lc_act/normalize.py`
- Create: `vla/tests/test_normalize.py`
- Create: `vla/README.md` (install stub only; full loop text in Task 7)
- Modify: `.gitignore`
- Do **not** overwrite `vla/MODEL.md` (canonical LC-ACT card; already present).

**Interfaces:**
- Consumes: nothing
- Produces: `NormalizeStats(state_mean, state_std, action_mean, action_std)` with `apply_state`, `apply_action`, `invert_action`; `STATE_DIM=8`, `ACTION_DIM=7`, `HORIZON=16`

- [ ] **Step 1: Ignore venv/outputs/checkpoints**

Append to `.gitignore`:

```
vla/.venv/
vla/outputs/
```

- [ ] **Step 2: Write the failing normalize tests**

`vla/tests/test_normalize.py`:

```python
import torch

from lc_act.normalize import NormalizeStats


def test_apply_then_invert_action_is_identity():
    stats = NormalizeStats(
        state_mean=torch.zeros(8),
        state_std=torch.ones(8),
        action_mean=torch.tensor([1.0, 0, 0, 0, 0, 0, 0]),
        action_std=torch.tensor([2.0, 1, 1, 1, 1, 1, 1]),
    )
    raw = torch.zeros(2, 16, 7)
    raw[..., 0] = 5.0
    out = stats.invert_action(stats.apply_action(raw))
    assert torch.allclose(out, raw, atol=1e-5)


def test_std_is_clamped_away_from_zero():
    stats = NormalizeStats.from_tensors(
        state=torch.zeros(4, 8),
        action=torch.zeros(4, 16, 7),
    )
    assert torch.all(stats.state_std >= 1e-6)
    assert torch.all(stats.action_std >= 1e-6)
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd /home/goutham/mothership/starscream/vla
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install pytest
PYTHONPATH=. pytest tests/test_normalize.py -v
```

Expected: FAIL with `ModuleNotFoundError: lc_act.normalize`

- [ ] **Step 4: Write package files + implementation**

`vla/pyproject.toml`:

```toml
[project]
name = "lc-act"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = []

[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["lc_act*"]
```

`vla/requirements.txt`:

```
transformers
torchvision
lerobot[libero]
pyav
pytest
imageio
imageio-ffmpeg
numpy
```

`vla/pytest.ini`:

```ini
[pytest]
pythonpath = .
```

`vla/lc_act/types.py`:

```python
from dataclasses import dataclass

import torch

STATE_DIM = 8
ACTION_DIM = 7
HORIZON = 16
TOKEN_DIM = 512
CLIP_DIM = 512
RESNET_DIM = 512
N_HEADS = 8
N_ENCODER_LAYERS = 4
N_DECODER_LAYERS = 1
FFN_DIM = 2048
IMAGE_SIZE = 256
DATASET_FPS = 10
ENV_FPS = 20


@dataclass
class NormalizeStats:
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor

    def apply_state(self, state: torch.Tensor) -> torch.Tensor:
        return (state - self.state_mean) / self.state_std

    def apply_action(self, action: torch.Tensor) -> torch.Tensor:
        return (action - self.action_mean) / self.action_std

    def invert_action(self, action: torch.Tensor) -> torch.Tensor:
        return action * self.action_std + self.action_mean

    @classmethod
    def from_tensors(cls, state: torch.Tensor, action: torch.Tensor) -> "NormalizeStats":
        dims_state = tuple(range(state.ndim - 1))
        dims_action = tuple(range(action.ndim - 1))
        return cls(
            state_mean=state.mean(dim=dims_state),
            state_std=state.std(dim=dims_state, unbiased=False).clamp_min(1e-6),
            action_mean=action.mean(dim=dims_action),
            action_std=action.std(dim=dims_action, unbiased=False).clamp_min(1e-6),
        )
```

`vla/lc_act/normalize.py` re-exports the dataclass so the spec path exists:

```python
from lc_act.types import NormalizeStats

__all__ = ["NormalizeStats"]
```

`vla/lc_act/__init__.py` can be empty.

`vla/README.md` stub:

```markdown
# LC-ACT

Learning sandbox. Not the drone.

## Install

```bash
cd vla
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd /home/goutham/mothership/starscream/vla
source .venv/bin/activate
PYTHONPATH=. pytest tests/test_normalize.py -v
```

Expected: PASS (2 tests)

- [ ] **Step 6: Commit (only if the user asked)**

```bash
git add .gitignore vla/pyproject.toml vla/requirements.txt vla/pytest.ini vla/lc_act vla/tests/test_normalize.py vla/README.md
git commit -m "$(cat <<'EOF'
Add LcAct package scaffold and action/state normalization.

EOF
)"
```

---

### Task 2: Object-task filter + action-chunk padding

**Files:**
- Create: `vla/lc_act/data.py` (helpers only in this task; loader in Task 4)
- Create: `vla/tests/test_data.py`

**Interfaces:**
- Consumes: `HORIZON`, `ACTION_DIM` from `lc_act.types`
- Produces:
  - `is_object_task(instruction: str) -> bool`
  - `object_task_indices(task_to_index: dict[str, int]) -> set[int]`
  - `pad_action_chunk(actions: torch.Tensor, start: int, horizon: int) -> torch.Tensor`  # `(horizon, 7)`
  - `action_delta_timestamps(horizon: int = HORIZON, fps: int = DATASET_FPS) -> list[float]`

- [ ] **Step 1: Write the failing tests**

`vla/tests/test_data.py`:

```python
import torch

from lc_act.data import (
    action_delta_timestamps,
    is_object_task,
    object_task_indices,
    pad_action_chunk,
)


def test_object_filter_keeps_basket_picks_only():
    keep = "pick up the alphabet soup and place it in the basket"
    drop_spatial = (
        "pick up the black bowl between the plate and the ramekin and place it on the plate"
    )
    drop_long = "put both the alphabet soup and the cream cheese box in the basket"
    assert is_object_task(keep)
    assert not is_object_task(drop_spatial)
    assert not is_object_task(drop_long)


def test_object_task_indices_uses_strings_not_hub_order():
    mapping = {
        "pick up the alphabet soup and place it in the basket": 17,
        "pick up the black bowl and place it on the plate": 3,
    }
    assert object_task_indices(mapping) == {17}


def test_pad_action_chunk_repeats_last_row():
    actions = torch.tensor([[1.0, 0, 0, 0, 0, 0, -1], [2.0, 0, 0, 0, 0, 0, 1]])
    chunk = pad_action_chunk(actions, start=0, horizon=16)
    assert chunk.shape == (16, 7)
    assert torch.equal(chunk[0], actions[0])
    assert torch.equal(chunk[1], actions[1])
    assert torch.equal(chunk[-1], actions[-1])


def test_delta_timestamps_are_16_steps_at_10hz():
    deltas = action_delta_timestamps()
    assert deltas == [i * 0.1 for i in range(16)]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/goutham/mothership/starscream/vla
source .venv/bin/activate
PYTHONPATH=. pytest tests/test_data.py -v
```

Expected: FAIL with `ModuleNotFoundError` or `ImportError` for `is_object_task`

- [ ] **Step 3: Implement helpers in `data.py`**

```python
import re

import torch

from lc_act.types import ACTION_DIM, DATASET_FPS, HORIZON

_OBJECT_TASK = re.compile(
    r"^pick up the .+ and place it in the basket$",
    re.IGNORECASE,
)


def is_object_task(instruction: str) -> bool:
    return bool(_OBJECT_TASK.fullmatch(instruction.strip()))


def object_task_indices(task_to_index: dict[str, int]) -> set[int]:
    return {idx for task, idx in task_to_index.items() if is_object_task(task)}


def pad_action_chunk(actions: torch.Tensor, start: int, horizon: int) -> torch.Tensor:
    if actions.ndim != 2 or actions.shape[-1] != ACTION_DIM:
        raise ValueError(f"expected (T, {ACTION_DIM}), got {tuple(actions.shape)}")
    end = min(start + horizon, actions.shape[0])
    piece = actions[start:end]
    if piece.shape[0] == 0:
        raise ValueError(f"start {start} is past episode length {actions.shape[0]}")
    if piece.shape[0] < horizon:
        pad = piece[-1:].repeat(horizon - piece.shape[0], 1)
        piece = torch.cat([piece, pad], dim=0)
    return piece


def action_delta_timestamps(horizon: int = HORIZON, fps: int = DATASET_FPS) -> list[float]:
    return [i / fps for i in range(horizon)]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH=. pytest tests/test_data.py -v
```

Expected: PASS (4 tests)

- [ ] **Step 5: Commit (only if the user asked)**

```bash
git add vla/lc_act/data.py vla/tests/test_data.py
git commit -m "$(cat <<'EOF'
Filter LIBERO-Object instructions and pad action chunks.

EOF
)"
```

---

### Task 3: `LcAct` (fake vision/text in tests)

**Files:**
- Create: `vla/lc_act/model.py`
- Create: `vla/tests/test_model.py`

**Interfaces:**
- Consumes: `TOKEN_DIM`, `CLIP_DIM`, `RESNET_DIM`, `STATE_DIM`, `ACTION_DIM`, `HORIZON`, `N_HEADS`, `N_ENCODER_LAYERS`, `N_DECODER_LAYERS`, `FFN_DIM`, `IMAGE_SIZE` from `types.py`
- Produces:
  - `class SpatialVision(Protocol)` with `encode(images: torch.Tensor) -> torch.Tensor`  # `(B, N, RESNET_DIM)` spatial tokens
  - `class TextEncoder(Protocol)` with `encode(texts: list[str]) -> torch.Tensor`  # `(B, CLIP_DIM)`
  - `class LcAct(nn.Module)`
    - `__init__(self, vision: SpatialVision, text: TextEncoder, d_model: int = TOKEN_DIM, n_encoder_layers: int = N_ENCODER_LAYERS, n_decoder_layers: int = N_DECODER_LAYERS, n_heads: int = N_HEADS, ffn_dim: int = FFN_DIM, horizon: int = HORIZON)`
    - `forward(self, workspace: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor, tasks: list[str]) -> torch.Tensor`  # `(B,H,7)`
  - `def freeze_module(module: nn.Module) -> None`
  - `class ResNetSpatial` — **not constructed in unit tests**. Lazy-import torchvision. Shared stem, no avgpool/fc. ImageNet normalize inside `encode`.
  - `class ClipTextEncoder` — **not constructed in unit tests**. Lazy-import `transformers`. `CLIPTextModelWithProjection` + tokenizer. Freeze in `__init__`. No CLIP vision tower.

`LcAct` uses **one shared** `vision.encode` for workspace and wrist. Project spatial tokens `RESNET_DIM → d_model`, text `CLIP_DIM → d_model`, state `8 → d_model`. Concatenate `[workspace patches | wrist patches | language | proprio]`. Transformer **encoder** (4 layers, 8 heads, FFN 2048, `batch_first=True`). **H learned action queries** go through a **1-layer transformer decoder** (cross-attend to encoder memory). Linear head → `(H, 7)`. Do **not** concat queries into the encoder and slice the last H tokens — that is the rejected CLIP-CLS recipe.

Fake modules used in tests (ignore pixels; no Hub/ImageNet download):

```python
class FakeVision(nn.Module):
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros(images.shape[0], 4, RESNET_DIM, device=images.device)


class FakeText(nn.Module):
    def encode(self, texts: list[str]) -> torch.Tensor:
        return torch.zeros(len(texts), CLIP_DIM)
```

- [ ] **Step 1: Write the failing tests**

`vla/tests/test_model.py`:

```python
import torch
from torch import nn

from lc_act.model import LcAct, freeze_module
from lc_act.types import ACTION_DIM, CLIP_DIM, HORIZON, IMAGE_SIZE, RESNET_DIM


class FakeVision(nn.Module):
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros(images.shape[0], 4, RESNET_DIM, device=images.device)


class FakeText(nn.Module):
    def encode(self, texts: list[str]) -> torch.Tensor:
        return torch.zeros(len(texts), CLIP_DIM)


def test_forward_shape_is_batch_horizon_action():
    model = LcAct(FakeVision(), FakeText())
    b = 2
    workspace = torch.zeros(b, 3, IMAGE_SIZE, IMAGE_SIZE)
    wrist = torch.zeros(b, 3, IMAGE_SIZE, IMAGE_SIZE)
    state = torch.zeros(b, 8)
    out = model(workspace, wrist, state, ["pick up the alphabet soup and place it in the basket"] * b)
    assert out.shape == (b, HORIZON, ACTION_DIM)


def test_freeze_module_sets_requires_grad_false():
    linear = nn.Linear(4, 4)
    assert linear.weight.requires_grad
    freeze_module(linear)
    assert not linear.weight.requires_grad
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=. pytest tests/test_model.py -v
```

Expected: FAIL importing `LcAct`

- [ ] **Step 3: Implement `model.py`**

Keep helpers under ~30 lines. Split `_as_nchw_float`, `_make_encoder`, `_make_decoder` if `__init__`/`forward` grow.

```python
from typing import Protocol

import torch
from torch import nn

from lc_act.types import (
    ACTION_DIM,
    CLIP_DIM,
    FFN_DIM,
    HORIZON,
    N_DECODER_LAYERS,
    N_ENCODER_LAYERS,
    N_HEADS,
    RESNET_DIM,
    STATE_DIM,
    TOKEN_DIM,
)


class SpatialVision(Protocol):
    def encode(self, images: torch.Tensor) -> torch.Tensor: ...


class TextEncoder(Protocol):
    def encode(self, texts: list[str]) -> torch.Tensor: ...


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def _make_encoder(d_model: int, n_heads: int, ffn_dim: int, n_layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim, batch_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=n_layers)


def _make_decoder(d_model: int, n_heads: int, ffn_dim: int, n_layers: int) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim, batch_first=True,
    )
    return nn.TransformerDecoder(layer, num_layers=n_layers)


class LcAct(nn.Module):
    def __init__(
        self,
        vision: SpatialVision,
        text: TextEncoder,
        d_model: int = TOKEN_DIM,
        n_encoder_layers: int = N_ENCODER_LAYERS,
        n_decoder_layers: int = N_DECODER_LAYERS,
        n_heads: int = N_HEADS,
        ffn_dim: int = FFN_DIM,
        horizon: int = HORIZON,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.text = text
        self.horizon = horizon
        self.vision_proj = nn.Linear(RESNET_DIM, d_model)
        self.text_proj = nn.Linear(CLIP_DIM, d_model)
        self.state_proj = nn.Linear(STATE_DIM, d_model)
        self.action_queries = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        self.encoder = _make_encoder(d_model, n_heads, ffn_dim, n_encoder_layers)
        self.decoder = _make_decoder(d_model, n_heads, ffn_dim, n_decoder_layers)
        self.action_head = nn.Linear(d_model, ACTION_DIM)

    def forward(
        self,
        workspace: torch.Tensor,
        wrist: torch.Tensor,
        state: torch.Tensor,
        tasks: list[str],
    ) -> torch.Tensor:
        ws = self.vision_proj(self.vision.encode(workspace))
        wr = self.vision_proj(self.vision.encode(wrist))
        tx = self.text_proj(self.text.encode(tasks)).unsqueeze(1)
        st = self.state_proj(state).unsqueeze(1)
        memory = self.encoder(torch.cat([ws, wr, tx, st], dim=1))
        queries = self.action_queries.unsqueeze(0).expand(state.shape[0], -1, -1)
        decoded = self.decoder(queries, memory)
        return self.action_head(decoded)
```

Add `ResNetSpatial` and `ClipTextEncoder` after `LcAct`. Do **not** import `torchvision` or `transformers` at module top.

```python
def _as_nchw_float(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4:
        raise ValueError(f"expected 4D image batch, got {tuple(images.shape)}")
    if images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2)
    x = images.float()
    if x.max() > 1.5:
        x = x / 255.0
    return x


class ResNetSpatial(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        self.stem = nn.Sequential(*list(net.children())[:-2])
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        x = (_as_nchw_float(images) - self.mean) / self.std
        feat = self.stem(x.to(dtype=self.mean.dtype))
        return feat.flatten(2).transpose(1, 2)


class ClipTextEncoder(nn.Module):
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32") -> None:
        super().__init__()
        from transformers import AutoTokenizer, CLIPTextModelWithProjection

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_id)
        freeze_module(self.model)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True,
        )
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        return self.model(**tokens).text_embeds
```

`ResNetSpatial` and `ClipTextEncoder` must follow the module when `.to(device)` is called (they are `self.vision` / `self.text` on `LcAct`). `encode` must run on `self.mean.device` / `self.device`.

- [ ] **Step 4: Run tests to verify they pass**

```bash
PYTHONPATH=. pytest tests/test_model.py -v
```

Expected: PASS (2 tests). Must not download CLIP or ImageNet weights.

- [ ] **Step 5: Commit (only if the user asked)**

```bash
git add vla/lc_act/model.py vla/tests/test_model.py
git commit -m "$(cat <<'EOF'
Add LC-ACT spatial ResNet + frozen CLIP text + action-query decoder.

EOF
)"
```


---

### Task 4: `ObjectVLADataset` (no Hub in tests)

**Files:**
- Modify: `vla/lc_act/data.py`
- Modify: `vla/tests/test_data.py`

**Interfaces:**
- Consumes: helpers from Task 2, `NormalizeStats` from Task 1
- Produces:
  - `@dataclass class Sample` with `workspace: torch.Tensor`, `wrist: torch.Tensor`, `state: torch.Tensor`, `action: torch.Tensor`, `task: str`
  - `class ObjectVLADataset(torch.utils.data.Dataset)`
    - `__init__(self, samples: list[Sample], stats: NormalizeStats)`
    - `__getitem__` returns `Batch`-compatible tensors **already normalized** except images stay uint8 HWC `256×256×3` (ImageNet normalize happens inside `ResNetSpatial`)
  - `def collate(samples: list[Sample]) -> Batch`
  - `def load_object_dataset(repo_id: str = "lerobot/libero") -> tuple[ObjectVLADataset, NormalizeStats, list[str]]` — **not called by unit tests**

Add `Batch` to `types.py`:

```python
@dataclass
class Batch:
    workspace: torch.Tensor  # (B, H, W, 3) uint8
    wrist: torch.Tensor
    state: torch.Tensor      # (B, 8) normalized
    action: torch.Tensor     # (B, H, 7) normalized
    tasks: list[str]
```

`load_object_dataset` (used by train.py) loads metadata first, then constructs the dataset with a closed-over `allowed` set:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

meta = LeRobotDatasetMetadata(repo_id)
mapping = _task_to_index(meta)
allowed = object_task_indices(mapping)
if not allowed:
    raise RuntimeError(f"no Object-suite tasks in {repo_id}")
raw = LeRobotDataset(
    repo_id,
    episode_filter=lambda ep: int(ep["task_index"]) in allowed,
    delta_timestamps={"action": action_delta_timestamps()},
    video_backend="pyav",
)
```

If `pyav` is missing, catch the import/backend error and raise `RuntimeError("install pyav: pip install pyav")` from the original exception (`raise ... from err`). Do not swallow Hub errors.

If `delta_timestamps` yields action shape `(H, 7)` already, `__getitem__` uses it. If a tail frame is short, `pad_action_chunk`. Fit `NormalizeStats.from_tensors` on **all subset states and actions** (one pass). 454 episodes is fine; do not load images in the stats pass if you can read parquet-only — if LeRobot always decodes video, accept the one-time cost.

`__getitem__` must not copy the whole dataset into RAM. Store the `LeRobotDataset` and indices; wrap in `ObjectVLADataset` that holds `raw` + `stats` + `horizon`.

Revise the in-memory `samples: list[Sample]` idea: tests use a tiny in-memory dataset class, train uses the LeRobot wrapper.

```python
class ObjectVLADataset(torch.utils.data.Dataset):
    def __init__(self, raw: Any, stats: NormalizeStats, horizon: int = HORIZON) -> None:
        self.raw = raw
        self.stats = stats
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> Sample:
        row = self.raw[index]
        action = row["action"]
        if action.ndim == 1:
            action = pad_action_chunk(action.unsqueeze(0), 0, self.horizon)
        elif action.shape[0] < self.horizon:
            action = pad_action_chunk(action, 0, self.horizon)
        return Sample(
            workspace=_hwc_uint8(row["observation.images.image"]),
            wrist=_hwc_uint8(row["observation.images.image2"]),
            state=self.stats.apply_state(row["observation.state"].float()),
            action=self.stats.apply_action(action.float()),
            task=row["task"] if isinstance(row["task"], str) else row["task"][0],
        )
```

For tests, `raw` is a list-like of dicts.

- [ ] **Step 1: Write the failing test**

Append to `test_data.py`:

```python
from lc_act.data import ObjectVLADataset, collate
from lc_act.types import NormalizeStats


class _FakeRaw(list):
    pass


def test_dataset_getitem_normalizes_and_collate_batches():
    action = torch.ones(16, 7)
    state = torch.ones(8)
    image = torch.zeros(256, 256, 3, dtype=torch.uint8)
    raw = _FakeRaw([
        {
            "observation.images.image": image,
            "observation.images.image2": image,
            "observation.state": state,
            "action": action,
            "task": "pick up the alphabet soup and place it in the basket",
        }
    ])
    stats = NormalizeStats.from_tensors(state.unsqueeze(0), action.unsqueeze(0))
    ds = ObjectVLADataset(raw, stats)
    batch = collate([ds[0], ds[0]])
    assert batch.workspace.shape == (2, 256, 256, 3)
    assert batch.state.shape == (2, 8)
    assert batch.action.shape == (2, 16, 7)
    assert torch.allclose(batch.action, torch.zeros_like(batch.action), atol=1e-5)
```

- [ ] **Step 2: Run the new test to verify it fails**

```bash
PYTHONPATH=. pytest tests/test_data.py::test_dataset_getitem_normalizes_and_collate_batches -v
```

Expected: FAIL (`ObjectVLADataset` missing)

- [ ] **Step 3: Implement `Sample`, `ObjectVLADataset`, `collate`, `load_object_dataset`**

`collate`:

```python
def collate(samples: list[Sample]) -> Batch:
    return Batch(
        workspace=torch.stack([s.workspace for s in samples]),
        wrist=torch.stack([s.wrist for s in samples]),
        state=torch.stack([s.state for s in samples]),
        action=torch.stack([s.action for s in samples]),
        tasks=[s.task for s in samples],
    )
```

- [ ] **Step 4: Run all data tests**

```bash
PYTHONPATH=. pytest tests/test_data.py -v
```

Expected: PASS. Still no Hub download.

- [ ] **Step 5: Commit (only if the user asked)**

```bash
git add vla/lc_act/data.py vla/lc_act/types.py vla/tests/test_data.py
git commit -m "$(cat <<'EOF'
Load Object-suite frames into a typed LcAct dataset.

EOF
)"
```

---

### Task 5: Train CLI

**Files:**
- Create: `vla/lc_act/train.py`
- Modify: `vla/lc_act/model.py` (trainable `state_dict` helper)

**Interfaces:**
- Consumes: `load_object_dataset`, `LcAct`, `ResNetSpatial`, `ClipTextEncoder`, `collate`, `Batch`, `NormalizeStats`
- Produces:
  - `python -m lc_act.train --out vla/outputs/lc_act --epochs 20 --batch-size 8`
  - checkpoint `out/last.pt` with keys `trainable`, `stats` (`NormalizeStats` tensors), `horizon`, `tasks`
  - `def trainable_state_dict(model: LcAct) -> dict[str, torch.Tensor]` — omit keys starting with `text.` (frozen CLIP). Keep `vision.` (trainable ResNet).
  - `def load_checkpoint(path: Path, device: torch.device) -> tuple[LcAct, NormalizeStats]`

Train loop (in `train.py`, split into `parse_args`, `make_loader`, `train_one_epoch`, `save_checkpoint`, `main`):

- device = CUDA if available else CPU (CPU is allowed only for a 1-step smoke; real train needs CUDA)
- `LcAct(ResNetSpatial(pretrained=True), ClipTextEncoder()).to(device)`
- `DataLoader(..., batch_size=8, num_workers=0, collate_fn=collate, shuffle=True)`
- AdamW lr `1e-4` on `filter(lambda p: p.requires_grad, model.parameters())`
- AMP: `torch.autocast("cuda")` + `GradScaler` when CUDA
- loss = `F.l1_loss(pred, batch.action)`
- images: train just passes `batch.workspace` / `batch.wrist`; `ResNetSpatial.encode` converts uint8 HWC → NCHW and ImageNet-normalizes
- log each epoch: `epoch={i} l1={mean:.4f} samples/s={n:.1f}`
- wrap the epoch in `try/except torch.cuda.OutOfMemoryError` → print the spec message → `sys.exit(1)`
- cap: `--max-hours 2` default; stop after that even if epochs remain
- do not import wandb

`save_checkpoint`:

```python
torch.save(
    {
        "trainable": trainable_state_dict(model),
        "stats": {
            "state_mean": stats.state_mean.cpu(),
            "state_std": stats.state_std.cpu(),
            "action_mean": stats.action_mean.cpu(),
            "action_std": stats.action_std.cpu(),
        },
        "horizon": model.horizon,
        "tasks": tasks,
    },
    path,
)
```

`load_checkpoint`: build `LcAct(ResNetSpatial(pretrained=False), ClipTextEncoder())`, `load_state_dict(trainable, strict=False)`, rebuild `NormalizeStats`. If `"stats"` missing: `raise RuntimeError("checkpoint missing NormalizeStats; refuse to eval")`. `pretrained=False` avoids a second ImageNet download at eval; weights come from the checkpoint.

- [ ] **Step 1: Write a failing unit test for `trainable_state_dict`**

`vla/tests/test_model.py` add:

```python
from lc_act.model import trainable_state_dict


def test_trainable_state_dict_skips_text_keys():
    class Text(FakeText):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.ones(CLIP_DIM))

    model = LcAct(FakeVision(), Text())
    keys = trainable_state_dict(model)
    assert all(not k.startswith("text.") for k in keys)
    assert any(k.startswith("action_head.") for k in keys)
```

- [ ] **Step 2: Run it to verify it fails**

```bash
PYTHONPATH=. pytest tests/test_model.py::test_trainable_state_dict_skips_text_keys -v
```

Expected: FAIL (`trainable_state_dict` missing)

- [ ] **Step 3: Implement helper + `train.py`**

```python
def trainable_state_dict(model: LcAct) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("text.")}
```

`train.py` `main` must be runnable as `python -m lc_act.train` from `vla/` with the venv active. Default `--out outputs/lc_act` (relative to cwd).

- [ ] **Step 4: Run unit tests**

```bash
PYTHONPATH=. pytest tests/test_model.py -v
```

Expected: PASS

- [ ] **Step 5: Smoke the CLI help (no dataset download required)**

```bash
cd /home/goutham/mothership/starscream/vla
source .venv/bin/activate
python -m lc_act.train --help
```

Expected: prints args, exits 0

- [ ] **Step 6: Commit (only if the user asked)**

```bash
git add vla/lc_act/train.py vla/lc_act/model.py vla/tests/test_model.py
git commit -m "$(cat <<'EOF'
Add LcAct training loop and checkpoint format.

EOF
)"
```

---

### Task 6: Eval CLI + video

**Files:**
- Create: `vla/lc_act/obs.py`
- Create: `vla/tests/test_obs.py`
- Create: `vla/lc_act/eval.py`

**Interfaces:**
- Consumes: `load_checkpoint`, `NormalizeStats.invert_action`, gym `LiberoEnv`
- Produces:
  - `flip_hw(image: torch.Tensor | np.ndarray) -> same type` — reverse height and width (`[::-1, ::-1]` on HWC)
  - `pack_state(obs: dict) -> torch.Tensor`  # `(8,)` from `pixels_agent_pos` layout: eef pos (3), axis-angle from quat (3), gripper qpos (2)
  - `python -m lc_act.eval --ckpt outputs/lc_act/last.pt --episodes 10 --seed 0 --video outputs/lc_act/soup_ep0.mp4`
  - prints `successes=X/10` and writes the mp4 for episode 0 always

Axis-angle from quaternion (xyzw as LIBERO/robosuite uses):

```python
def quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    # quat = (x, y, z, w)
    xyz = quat[:3]
    w = float(quat[3])
    norm = np.linalg.norm(xyz)
    if norm < 1e-8:
        return np.zeros(3, dtype=np.float32)
    axis = xyz / norm
    angle = 2.0 * np.arctan2(norm, w)
    return (axis * angle).astype(np.float32)
```

Env construction (single env, not vector):

```python
from libero.libero import benchmark
from lerobot.envs.libero import LiberoEnv

os.environ.setdefault("MUJOCO_GL", "egl")

suite = benchmark.get_benchmark_dict()["libero_object"]()
env = LiberoEnv(
    task_suite=suite,
    task_id=0,
    task_suite_name="libero_object",
    episode_length=280,
    obs_type="pixels_agent_pos",
    control_mode="relative",
    observation_width=256,
    observation_height=256,
    init_states=True,
)
```

If EGL fails (`Exception` mentioning EGL/OpenGL), print `MUJOCO_GL=egl failed; try export MUJOCO_GL=osmesa` and re-raise. Do not hang.

Action repeat: `ENV_FPS // DATASET_FPS` (=2). For each predicted chunk of 16, for each of 16 actions, step the env twice with the same 7-D vector.

Replan: after the chunk is consumed (32 env steps), encode current obs again.

On `terminated` or `info["is_success"]`, stop the episode. Count success if `info["is_success"]` is true. `LiberoEnv.step` resets internally on terminate — **do not step again after success**; `break` and call `env.reset()` yourself only at the start of the next episode.

Episode 0: append flipped workspace frames (or `env.render()`) to a list; `imageio.mimsave(video_path, frames, fps=20)`.

Missing stats in ckpt: already refused by `load_checkpoint`.

- [ ] **Step 1: Write failing obs tests**

`vla/tests/test_obs.py`:

```python
import numpy as np
import torch

from lc_act.obs import flip_hw, pack_state, quat_to_axis_angle


def test_flip_hw_rotates_180():
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    out = flip_hw(image)
    assert out[0, 0, 0] == image[-1, -1, 0]
    assert out[-1, -1, 0] == image[0, 0, 0]


def test_identity_quat_axis_angle_is_zero():
    assert np.allclose(quat_to_axis_angle(np.array([0, 0, 0, 1], dtype=np.float32)), 0)


def test_pack_state_is_8d():
    obs = {
        "robot_state": {
            "eef": {
                "pos": np.array([0.1, 0.2, 0.3]),
                "quat": np.array([0, 0, 0, 1.0]),
            },
            "gripper": {"qpos": np.array([0.04, -0.04])},
        }
    }
    packed = pack_state(obs)
    assert packed.shape == (8,)
    assert torch.allclose(packed[:3], torch.tensor([0.1, 0.2, 0.3]))
```

Handle both the gym dict above and a nested `pixels` key — `pack_state` reads `obs["robot_state"]` if present else `obs["observation.state"]` if already 8-D.

- [ ] **Step 2: Run tests to verify they fail**

```bash
PYTHONPATH=. pytest tests/test_obs.py -v
```

Expected: FAIL importing `lc_act.obs`

- [ ] **Step 3: Implement `obs.py` + `eval.py`**

Keep `eval.py` functions: `make_env`, `obs_to_tensors`, `run_episode`, `main`.

`obs_to_tensors(obs, stats, device)`:
- workspace = flip_hw(obs["pixels"]["image"])
- wrist = flip_hw(obs["pixels"]["image2"])
- state = stats.apply_state(pack_state(obs).to(device))

- [ ] **Step 4: Run obs tests**

```bash
PYTHONPATH=. pytest tests/test_obs.py tests/test_model.py tests/test_data.py tests/test_normalize.py -v
```

Expected: all PASS

- [ ] **Step 5: CLI help**

```bash
python -m lc_act.eval --help
```

Expected: exits 0

- [ ] **Step 6: Commit (only if the user asked)**

```bash
git add vla/lc_act/obs.py vla/lc_act/eval.py vla/tests/test_obs.py
git commit -m "$(cat <<'EOF'
Evaluate LcAct in LIBERO-Object and record a rollout video.

EOF
)"
```

---

### Task 7: README + first real train/eval

**Files:**
- Modify: `vla/README.md`
- Modify: `docs/superpowers/specs/2026-09-14-tiny-vla-libero-design.md` (status line → implemented) and `vla/MODEL.md` if measured sizes drift

**Interfaces:**
- Consumes: working `train` / `eval` CLIs
- Produces: a README a beginner can follow; a checkpoint; `successes=X/10`; `soup_ep0.mp4`

README must explain, in order:

1. This is a tabletop arm, not the x500.
2. The three boxes: vision, language, action, then the closed loop.
3. Install (venv + CUDA torch first + `pip install -r requirements.txt` + `pip install -e .`)
4. `export MUJOCO_GL=egl`
5. Train: `python -m lc_act.train --out outputs/lc_act --epochs 20 --batch-size 8`
6. Eval: `python -m lc_act.eval --ckpt outputs/lc_act/last.pt --episodes 10 --seed 0 --video outputs/lc_act/soup_ep0.mp4`
7. Done = at least 2/10 on soup + the video. If 0/10 after 20 epochs, say so; do not silently train overnight.
8. Mapping: LcAct → pose deltas → Panda  equals  HoverPolicy → TrajectorySetpoint → PX4.

- [ ] **Step 1: Write the README sections above**

- [ ] **Step 2: Install remaining deps if Task 1 only installed torch+pytest**

```bash
cd /home/goutham/mothership/starscream/vla
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

If `lerobot[libero]` fails on Python 3.12, stop and record the error; do not pin a random old robosuite without checking current LeRobot docs.

- [ ] **Step 3: Run the unit suite**

```bash
PYTHONPATH=. pytest tests/ -v
```

Expected: PASS, no Hub, no CLIP download required

- [ ] **Step 4: Train**

```bash
export MUJOCO_GL=egl
python -m lc_act.train --out outputs/lc_act --epochs 20 --batch-size 8
```

Expected: downloads `lerobot/libero` (~1.9 GB), CLIP text, and ImageNet ResNet-18 once; epoch logs; writes `outputs/lc_act/last.pt`. If CUDA OOM, retry `--batch-size 4`. If still OOM, add `--no-wrist` only after checking with the user (spec says drop wrist on OOM). Wall-clock cap 2 h.

- [ ] **Step 5: Eval 10 soup episodes**

```bash
python -m lc_act.eval --ckpt outputs/lc_act/last.pt --episodes 10 --seed 0 --video outputs/lc_act/soup_ep0.mp4
```

Expected: prints `successes=X/10`. Done if X >= 2 and the mp4 exists and is playable. If X == 0, do **not** mark the spec done; write the measured X into the README “Results” line and stop for a human decision (more epochs vs soup-only subset).

- [ ] **Step 6: Commit code+README, not weights (only if the user asked)**

Do not commit `vla/outputs/` or `.venv`.

```bash
git add vla/README.md
git commit -m "$(cat <<'EOF'
Document the LcAct observe-act loop and how to train it.

EOF
)"
```

---

## Spec coverage (self-review)

| Spec requirement | Task |
| --- | --- |
| Isolated `vla/` venv, not ROS | 1 |
| `lerobot/libero` 1.9 GB, pyav | 4, 7 |
| Object-task regex, no hard-coded Hub indices | 2, 4 |
| H=16 chunks, pad tail | 2 |
| z-score stats in checkpoint | 1, 5 |
| Frozen CLIP **text**; trainable ResNet-18 spatial | 3, 5 |
| Transformer + action queries → (H,7) | 3 |
| L1, AdamW 1e-4, batch 8, AMP, 20 epochs, 2 h cap | 5 |
| stdout logs, no wandb | 5 |
| CUDA OOM message | 5 |
| Eval task 0, relative, 280 steps, EGL, 10 eps, seed in README | 6, 7 |
| Video of episode 0 | 6 |
| 2/10 success bar | 7 |
| Missing stats refuse eval | 5 |
| Tests without 1.9 GB download | 1–6 |
| Image 180° flip + 8-D state pack (needed for the spec’s eval to work) | 6 |
| 10 Hz policy vs 20 Hz env | 6 |
| Single env, not vector | 6 |
| No dummy_policy / PX4 changes | all |

Stretch cream-cheese eval is **not** in a task (spec: not required for done).
