# Model card: LC-ACT

**Status:** approved. Canonical copy for implementers: `vla/MODEL.md`. Keep that file in sync with code.  
**Replaces:** the spec’s 4-token CLIP TinyVLA (CLS vectors only).

## Model details

| | |
| --- | --- |
| Name | LC-ACT (language-conditioned action chunking transformer) |
| Task | LIBERO-Object: 10 pick-and-place instructions, Franka Panda in MuJoCo |
| Primary eval | “pick up the alphabet soup and place it in the basket” |
| License of parts | ImageNet ResNet-18 (torchvision), CLIP ViT-B/32 text (OpenAI/MIT), LIBERO demos (benchmark license) |
| Authors of recipe | ACT (Zhao et al., 2023); OFT L1+chunks (Kim et al., 2025); LIBERO ResNet-T + FiLM/language (Liu et al., 2023) |

LC-ACT is a **small imitation policy**, not a pretrained 7B VLA. It copies the control recipe that actually moves LIBERO success rates: spatial vision, action chunks, continuous L1, wrist camera, proprio, language as extra tokens. It does **not** copy OpenVLA’s 7B backbone (25+ GB to fine-tune).

## Why this, not the 4-token CLIP sketch

Collapsing each camera to one CLIP vector throws away grasp geometry (where the can is in the image). ACT and LIBERO’s ResNet-T keep a **spatial feature map**. OpenVLA-OFT (Kim et al., 2025) then showed, on LIBERO:

- Parallel decoding + **action chunking**: +14 points average vs autoregressive OpenVLA (76.5% → 90.2%).
- **Continuous L1** vs discrete tokens: +5 more (→ 95.3%). L1 matched diffusion on LIBERO; diffusion was slower.
- Wrist + proprio + language, filtered demos: **98.4% on LIBERO-Object** (7B model, not ours).

Diffusion Policy trained from scratch already hits **92.5% Object**. A 7B VLM is not required for this suite. Spatial chunks + L1 are.

Rejected for this laptop (RTX 4060 8 GB):

| Candidate | Why not |
| --- | --- |
| OpenVLA / OpenVLA-OFT 7B | Fine-tune 25–62 GB VRAM |
| SmolVLA 450M | LeRobot: 10–16 GB VRAM at batch 8 |
| MiniVLA ~1B | Same class; L40S paper model |
| TinyVLA (Wen et al.) | 0.4–1.3B VLM + diffusion head |
| CLIP CLS-only TinyVLA (old spec) | No spatial tokens; likely a vision-blind MLP in disguise |
| ACT CVAE | Extra KL; OFT found plain L1 enough on LIBERO |
| Flow matching / π0 | 3B, 24 GB+ |

## Architecture

**Inputs (one timestep)**

- Workspace RGB 256×256 (dataset `observation.images.image`)
- Wrist RGB 256×256 (`image2`)
- Proprio 8-D (eef xyz + axis-angle + gripper qpos)
- Language string (CLIP-tokenized)

**Backbones**

- **Vision:** ResNet-18, ImageNet init, **weights shared** across cameras, **trainable**. Strip the global pool; keep the last feature map (512×8×8 at 256 px, or 512×7×7 at 224). Flatten to spatial tokens, then add ACT 2-D sinusoidal position embeddings and a learned camera embedding (workspace vs wrist). This is ACT + LIBERO BCTransformerPolicy.
- **Language:** Frozen CLIP ViT-B/32 **text encoder only**. One 512-D sentence embedding → linear to `d_model`. LIBERO’s embedding ablation found CLIP ≈ BERT ≈ GPT-2 as a task id for these short commands (Liu et al., Table 3). We do not need a tiny LLM.
- **Proprio:** linear 8 → `d_model`.

**Trunk (ACT-shaped, OFT-decoded)**

- Concatenate tokens: `[workspace patches | wrist patches | language | proprio]`. Each workspace/wrist patch is `vision + 2-D sinusoidal position + learned camera id`. Language and proprio get learned type tags.
- Transformer encoder: `d_model=512`, 8 heads, 4 layers, FFN 2048.
- **H=16** learned action queries; 1-layer transformer decoder (cross-attend to the encoder memory). Parallel decode the whole chunk in one pass (OFT).
- Linear head → `(16, 7)` relative pose+gripper.

**Loss:** mean L1 on the chunk in z-scored action space. No CVAE, no diffusion.

**Inference:** predict 16 steps, execute the chunk open-loop, replan. Dataset is 10 Hz; MuJoCo LIBERO is 20 Hz → repeat each action **twice**. Optional later: ACT temporal ensembling.

**Sizes (order-of-magnitude, not measured until built)**

| Piece | Params | Train? |
| --- | --- | --- |
| ResNet-18 (shared) | ~11.7M | yes |
| Transformer + head | ~30–50M | yes |
| CLIP text | ~63M | **frozen** |
| Trainable total | ~40–60M | |
| VRAM target | ACT class: ~2–6 GB at batch 8 (LeRobot hardware guide) | |

## Training data

[`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) (~1.9 GB). Keep episodes whose instruction matches `pick up the .+ and place it in the basket` (10 Object tasks). Eval on task 0 first so language can still fail visibly on cream cheese later.

Normalize state/action with subset mean/std; store stats in the checkpoint.

Eval images must be rotated 180° relative to raw MuJoCo (LeRobot `LiberoProcessorStep`); dataset already follows that convention.

## Intended use

- Learn the VLA loop on a tabletop arm: image + language → action chunk → env.
- Same policy slot as Starscream `HoverPolicy`, different body.

Not intended: drone flight, OpenVLA-level generalization, beating 98% LIBERO-Object.

## Metrics

Project done bar (spec): **≥2 / 10** soup episodes + a video. That is a loop check, not a paper number.

What “accurate” means here: use the OFT/ACT ingredients so we are not leaving easy success on the table. Published scratch Diffusion Policy is 92.5% Object; we should not promise that on a first 2-hour laptop run.

## Risks / limitations

- 10 short Object instructions: language can still be ignored (visual shortcut). Cream-cheese eval is the check.
- H=16 at 10 Hz is ~1.6 s; OFT used K=8 at 20 Hz (~0.4 s). If the arm overshoots, drop H to 8 before adding diffusion.
- ResNet is not a VLM. Novel objects outside the 10 demos will fail.
- WSL 10 GB RAM: `num_workers=0`, stream video via pyav.

## Cite

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), 2023.
- Kim et al., *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* (OpenVLA-OFT), 2025. LIBERO-Object 98.4% with L1 + chunks + wrist.
- Liu et al., *LIBERO*, 2023. ResNet-T + language FiLM/token.
- Wen et al., *TinyVLA*, RA-L 2025. Different model (Pythia-VLM + diffusion); name collision only.
