# Frozen ViT Feature Extraction (PHASE 3)

Status (2026-11-21): **complete.** Training and restricted test embeddings were extracted with
the pinned checkpoint and verified. All numbers below are observed measurements on the reference
machine. No classifier was trained and no test metric was computed.

## 1. Environment (verified)

| Item | Value |
|---|---|
| PyTorch | 2.14.1+cu126 (CUDA runtime 12.6, cuDNN 9.10.02), from `https://download.pytorch.org/whl/cu126` |
| Transformers / huggingface_hub / safetensors | 5.24.0 / 2.4.0 / 0.8.0 |
| GPU / driver | NVIDIA GeForce GTX 1650, 4096 MiB, compute capability 7.5, driver 552.44 (`nvidia-smi`: CUDA ≤ 12.4) |
| Compatibility evidence | `torch.cuda.is_available()` True; native `sm_75` kernels in the wheel; CPU vs GPU max abs diff: matmul 5.3e-5, conv 3.6e-6, transformer layer 1.7e-6 |

Compatibility was established by measurement. The 12.6 runtime runs on the 12.4-reporting driver
through CUDA minor-version compatibility. Installation: `docs/setup.md` §6.

## 2. Checkpoint provenance

| Item | Value |
|---|---|
| Repository | `google/vit-base-patch16-224` (Apache-2.0; architecture ViTForImageClassification) |
| Revision (immutable commit) | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` (last modified 2023-09-05) |
| Files used | `config.json` (sha256 `abdf73cc…5ad19d`, git blob `21c61d3f…` = Hub), `preprocessor_config.json` (`90d1ae42…35c4a2`, git blob `70fbc148…` = Hub), `model.safetensors` (346,293,852 B, sha256 `1cea0711…62ccb5d` = Hub LFS sha256) |
| Not downloaded | `pytorch_model.bin` (pickle), `tf_model.h5`, `flax_model.msgpack` |
| Provenance manifest | `data/models/huggingface/google--vit-base-patch16-224/<revision>/checkpoint_manifest.json` (sha256 `b6f6584a…945eb0`) |
| Model config | hidden 768, 12 layers, 12 heads, patch 16, image 224, GELU, LayerNorm eps 1e-12 |

## 3. Preprocessing (checkpoint-specific)

`preprocessor_config.json` specifies `do_resize`, `size 224`, `do_normalize`, mean = std =
(0.5, 0.5, 0.5). The resampling filter and rescale factor are not in the file; Transformers'
defaults apply. The loaded `ViTImageProcessorPil` was checked programmatically:

`resize 224×224 (PIL bilinear, resample=2) → rescale 1/255 → normalise (x − 0.5) / 0.5`, input
`(B, 3, 224, 224)` float32. The output equals a manual PIL/NumPy implementation exactly (max diff
0.0). Upsampling from 32×32 to 224×224 is a documented domain shift (risk R-B3).

## 4. Representation (verified on the real checkpoint)

`ViTModel(add_pooling_layer=False, attn_implementation="eager", dtype=float32)` in eval mode with
frozen parameters under `torch.inference_mode()`. Embedding = `last_hidden_state[:, 0, :]`.

| Check (`vitgp features verify-model`, CUDA, 8 training images) | Result |
|---|---|
| Output shape / dtype | (8, 768) float32 |
| Equals final-LayerNorm output (forward hook) | yes |
| Max diff vs. manual LayerNorm(pre-LN sequence)[CLS] | 0.0 |
| Max diff vs. pre-LayerNorm CLS | 24.57 (i.e. the check discriminates) |
| Pooler / pooler output | absent / None |
| Classification head | not loaded (load report lists `classifier.weight/bias` as unexpected) |
| Parameters unchanged, `requires_grad`, training mode | unchanged, none, eval |
| Repeat, same device and batch | **bitwise identical** |
| Batch of 8 vs. single images | max abs diff 5.0e-6 (numerically consistent, not bitwise) |
| CUDA vs. CPU | max abs diff 1.7e-5 (numerically consistent, not bitwise) |

Consequence: bitwise reproducibility holds for a fixed device and batch size. Batch size and device
are therefore part of the cache identity, and cross-device equivalence is not claimed.

## 5. Batch size (measured before extraction)

| Batch | img/s | peak allocated MiB | peak reserved MiB |
|---|---|---|---|
| 1 (single-image smoke) | 26.8 | 345.5 | 388 |
| 4 | 38.6 | 373.2 | 422 |
| 8 | 35.9 | 410.3 | 478 |
| 16 | 36.7 | 484.5 | 598 |
| 32 | 37.0 | 633.1 | 806 |
| 64 | 40.2 | 930.5 | 1210 |
| 96 | 36.3 | 1230.6 | 1618 |

The forward pass is GPU-bound (≈ 44 img/s forward vs ≈ 528 img/s preprocessing). **Selected batch
size: 32**: same throughput as larger batches, with ~4× VRAM headroom (≈ 3.3 GiB free). It was fixed
in configuration and committed before extraction (commit `c640cce`). No OOM occurred.

## 6. Embedding caches

`cache_id = 0e18634ac2f81bca` (dataset `1839206c1462371f`, revision above, checkpoint file hashes,
processor settings, CLS-after-LayerNorm, float32, cuda, batch 32, eager attention, torch 2.14.1+cu126,
transformers 5.24.0).

| | Train | Test (restricted) |
|---|---|---|
| Location | `artifacts/features/1839206c1462371f/0e18634ac2f81bca/train/` | `…/restricted/test/` |
| Shape / dtype | (100,000, 768) float32 | (20,000, 768) float32 |
| Non-finite values | 0 | 0 |
| Shards (5,000 images) | 20 computed, 0 resumed | 4 computed, 0 resumed |
| Manifest SHA-256 | `519a10f1f085e912b848d672171cd212c541166c7c4a88a8986027c743f76e58` | `d00e7d99deb9aae8a0addeaff8b9e53ecb3ee16cd25a5baab517f07a1738e40b` |
| `embeddings.npy` SHA-256 | `6b10c3ad9e08a7dd50f6b20a29c14ae0a342ca49d5023f6f33f732347994ba10` | `edf60d1f04fd0fcb7a618aee636bf0e8a63c6cf57ce6c7ae004867e92ea5da73` |
| Index input SHA-256 | train index `9cc95934…0e29d14` | test index `56de69f2…7d7bb41` |
| Size on disk | 296 MiB | 60 MiB |
| Wall time / throughput | 2,940.6 s / 34.2 img/s | 597.8 s / 34.1 img/s |
| Peak RSS / peak VRAM (alloc/reserved) | 1,305 MiB / 633 / 806 MiB | 1,109 MiB / 633 / 806 MiB |

Training embedding L2 norms: min 21.66, mean 25.55, max 26.47. Test-cache value statistics exist
only inside its restricted manifest (integrity validation) and are not used or reported.

Validation (`vitgp features verify`): file hashes, exact `image_id` alignment with the dataset index
(row i ↔ index row i), shape, dtype and finiteness. Both caches pass.

## 7. Test isolation

- The test index was read only with purpose `feature_extraction` (extraction, verification) or
  `protocol_b_exclusion_mask`. Test embeddings were opened only with `feature_extraction`
  (integrity validation). All accesses are in `artifacts/ledger/test_access.jsonl`.
- `load_train_embeddings` refuses restricted paths. `validate_cache` on a restricted cache requires
  a logged authorisation. No test predictions, metrics, scaling, PCA or feature selection exist.
- Ledger note: the PHASE 3 entries show `git_dirty = true`. Two documentation files
  (`docs/setup.md`, `docs/experiment_protocol.md`) were being edited while extraction ran. Code,
  configuration, dependencies and tests were identical to commit `c640cce` (verified with
  `git diff c640cce -- src configs pyproject.toml requirements tests`: empty).

## 8. Protocols B and C (approved after PHASE 2)

| Artifact | Result | Manifest SHA-256 |
|---|---|---|
| Protocol C group folds (`group_folds/group_folds.csv`, seed 1 019 309 982 = derive_seed(20261121, "cv", "group_folds_exact_v1")) | 99,080 groups (98,160 singletons, 920 exact-duplicate pairs); 0 groups cross folds; every fold 10,000 REAL / 10,000 FAKE; 80,150 images in a different fold than Protocol A | `f54c626f64e4d5f9216f5f8d935c3d644df9c0f63b1c852ffb4a1e0b9814c207` |
| Protocol B exclusion mask (restricted) | 378 of 20,000 test images excluded (equals the frozen integrity count); not readable before final evaluation | `0a5a2588eb487a335c787fcc957357e2f5201babe5916861b5534c416345f305` |

## 9. Commands

```bash
vitgp features check            # versions, CUDA, native kernels, VRAM (no downloads)
vitgp features download         # explicit pinned download + provenance
vitgp features verify-model     # representation/preprocessing/determinism report
vitgp features benchmark --batch-sizes 1,4,8,16,32,64,96
vitgp features extract --split train
vitgp features extract --split test    # restricted; ledgered
vitgp features verify
vitgp data group-folds          # Protocol C
vitgp data protocol-b-mask      # Protocol B (restricted)
pytest -m checkpoint            # real-checkpoint tests (need the pinned files)
```
