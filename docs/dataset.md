# CIFAKE Data Engineering (PHASE 2)

Status (2026-11-21): **official CIFAKE acquired (manual Kaggle archive) and processed with the
full pipeline.** Observed real-data findings are in §12. Sections 1–10 describe the pipeline; §10
contains the earlier synthetic pilot (labelled **synthetic**). **Open item:** 378 exact
train/test duplicates require the project owner's review (§12.6).

## 1. Source

- Official dataset: <https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images>
  (`kaggle_ref: birdy654/cifake-real-and-ai-generated-synthetic-images`).
- Expected (not yet verified): `train/{REAL,FAKE}` 50,000 each, `test/{REAL,FAKE}` 10,000 each,
  32×32 RGB. Label map (approved, enforced by the configuration schema): `REAL = 0`, `FAKE = 1`.

## 2. How to obtain the dataset (explicit step)

Acquisition never happens as a side effect. Choose one option:

```bash
# A) Kaggle API: place kaggle.json in %USERPROFILE%\.kaggle\ (or ~/.kaggle/), then
python -m pip install kaggle
vitgp data acquire --kaggle

# B) Manual: download the zip in a browser from the URL above, then
vitgp data acquire --archive PATH/TO/archive.zip
```

Without credentials, `--kaggle` stops with exit code 6 and these instructions. Another dataset is
never substituted.

## 3. Pipeline and commands

| Step | Command | Requires | Output (git-ignored) |
|---|---|---|---|
| Acquire | `vitgp data acquire --kaggle` or `--archive PATH` | credentials or archive | `data/archives/<sha256>.zip`, `data/raw/cifake/`, `data/cifake_acquisition.json` |
| Validate | `vitgp data validate` | acquisition | `artifacts/data/cifake/<id>/validation/` |
| Index | `vitgp data index` | validation PASS | `.../index/train_index.csv`, `.../index/restricted/test_index.csv` |
| Audit | `vitgp data audit` | index | `.../audit/` (report, summary, features, groups, figures) |
| Integrity | `vitgp data integrity` | index, audit | `.../integrity_procedure/` (written first), `.../integrity/` |
| Folds | `vitgp data folds` | index (audit optional) | `.../folds/folds.csv` |
| Status | `vitgp data status` | — | prints state (no changes) |
| Verify | `vitgp data verify [--deep]` | — | re-hashes the archive, extraction and every artifact |

`<id>` = first 16 hex characters of the archive SHA-256. Exit codes: 0 OK, 3 configuration,
4 integrity/artifact/data error or test-access refusal, 5 validation failed, 6 acquisition cannot
proceed, 7 cross-split overlap detected (review required).

Every step except `status`/`verify` runs inside a `RunTracker` run (`artifacts/runs/`). The run
records wall time, CPU time, memory, Git state, the environment and hashed references to the
artifacts produced.

## 4. Guarantees

- **Original data preserved:** the archive is copied (never moved), stored as
  `data/archives/<sha256>.zip`, and verified after copying. The extraction is checked against the
  archive's member list (`verify --deep` also compares CRC-32 per file).
- **No overwrite / no duplicate download:** an existing verified copy is reused. A *different*
  archive, or unknown data at `data/raw/cifake/`, is refused with an explanation. Replacing data
  requires deliberate manual removal (explicit approval).
- **Safe extraction:** absolute paths, drive letters, UNC paths, `..`, symlinks, encrypted members,
  Windows-invalid/reserved names, case-insensitive collisions, file-vs-directory clashes, member
  count, total size and compression ratio (> 100:1 for members ≥ 10 MiB) are all checked *before*
  anything is written. Extraction streams into a staging directory that is renamed only on success.
- **Recovery:** interrupted copies, extractions and artifact writes leave only staging files,
  which are removed on the next attempt. A corrupt or incomplete Kaggle download fails its CRC check
  and is downloaded again once with `--force`.
- **Disk space:** checked before download (≥ `required_free_disk_gb`) and before extraction
  (archive copy + extracted size rounded to 4 KiB clusters + 256 MiB margin).
- **Credentials:** only their *presence* is checked. They are never read, logged or persisted, and
  tool output is redacted (credential environment values, 32-hex keys, `KGAT_` tokens, `"key"` fields).
- **Immutability:** each artifact directory carries `manifest.json` (file SHA-256s, sizes,
  parameters, input artifact hashes, Git state, config hash). Artifacts are never regenerated
  silently; `verify` detects modified, missing and unlisted files.
- **Bounded memory:** one image at a time; optional `n_jobs` worker processes (default 1).

## 5. Validation (mechanical split integrity)

| Severity | Codes |
|---|---|
| Fatal | `MISSING_CLASS_DIR`, `UNEXPECTED_CLASS_DIR`, `SYMLINK`, `NESTED_DIRECTORY`, `UNEXPECTED_FILE` (non-image in a class dir), `DUPLICATE_IMAGE_ID` (case-insensitive), `CORRUPT_IMAGE` (undecodable or truncated; full decode with `LOAD_TRUNCATED_IMAGES=False`), `FORMAT_NOT_ALLOWED`, `UNEXPECTED_IMAGE_SIZE`, `COUNT_MISMATCH` |
| Warning | `UNEXPECTED_ROOT_ENTRY`, `UNEXPECTED_FILE_IN_SPLIT`, `IGNORED_SYSTEM_FILE`, `NON_RGB_MODE`, `EXTENSION_FORMAT_MISMATCH` |

Nothing is repaired, removed or replaced. A `FAIL` report is stored and indexing is refused. For
the test split only mechanical information is reported: per-class *counts* (required) and
split-level format/size/mode tallies.

## 6. Index

CSV per split, sorted by `image_id` (`<split>/<CLASS>/<filename>`, Unicode code-point order),
UTF-8, LF line endings. Columns: `image_id, split, relpath, label, class_name, sha256,
pixel_sha256, width, height, format, mode, file_size`. Paths are relative to the dataset root,
which is recorded project-relative in the manifest. No absolute paths are stored.

**Test-index isolation:** `load_train_index` returns training records only. The test index is
read only by `vitgp.data.restricted.load_test_index`, which requires an approved purpose (currently
only `cross_split_integrity`) and appends every access to `artifacts/ledger/test_access.jsonl`. A
unit test scans the source to ensure no other module reads it.

## 7. Training-only audit

Scope: official training split only. The test split is never read.

- **Exact duplicates:** identical file SHA-256; separately, identical decoded-pixel SHA-256
  (catches re-encodings). Cross-class groups (same image labelled REAL and FAKE) are counted.
- **Candidate near-duplicates:** 64-bit DCT perceptual hash (imagehash-compatible definition:
  greyscale → 32×32 → 2-D DCT-II → top-left 8×8 → bit = coefficient > block median). The
  **pre-registered threshold** is Hamming distance ≤ 4 (`audit.phash_hamming_threshold`), fixed in
  configuration before any audit was run. Candidates are screening results for human review, **not
  confirmed duplicates**. The search is exact (multi-index hashing with pigeonhole guarantee; tested
  against brute force). Identical hashes are collapsed first, so memory stays bounded.
- **Observed property of this pHash (synthetic data and by construction):** median thresholding of
  64 coefficients sets exactly 32 bits (absent ties), so Hamming distances are even; threshold 4
  therefore admits distances 0, 2 and 4.
- **Observed limitation (synthetic pilot):** low-texture images (smooth gradients) produce many
  false-positive candidates (§10). Real CIFAKE candidates must be reviewed visually
  (`figures/near_duplicate_candidates.png`, training images only).
- **Formats, modes, dimensions** per class.
- **Compression:** estimated JPEG quality (IJG luminance-table sum ratio; approximate,
  verified within ±2 on Pillow-encoded images at q = 50/75/90/95), chroma subsampling,
  progressive flag, quantisation-table fingerprints per class, file size and bytes per pixel.
- **Colour/intensity:** per-channel mean/std, luminance mean/std.
- **Class differences (descriptive only):** Cohen's d, KS statistic and univariate ROC-AUC of each
  raw feature (FAKE vs REAL). Values far from 0.5 flag potential *shortcut* features. No p-values.
- Outputs: `audit_report.json`, `audit_summary.md` (generated from the report),
  `train_audit_features.csv`, `train_duplicate_groups.json`, `figures/feature_histograms.png`,
  `figures/near_duplicate_candidates.png`.

## 8. Cross-split integrity check (procedure version 1)

Recorded as its own artifact (`integrity_procedure/procedure.json`) **before** execution. It is
frozen: a later configuration with a different threshold is refused.

1. Exact overlap: test file SHA-256 or pixel SHA-256 equal to any training image.
2. Candidate near overlap: test pHash within the same pre-registered threshold (≤ 4) of any
   training pHash.
3. Output: aggregate counts and status (`PASS_NO_OVERLAP` or `OVERLAP_DETECTED_REVIEW_REQUIRED`).
   No test identifiers, previews, distance distributions or per-class test statistics. Test
   pHashes are computed transiently and discarded.

The split is never modified. Any overlap is documented as a benchmark limitation and escalated
(exit code 7). This check is not a test-set evaluation.

## 9. Stratified 5-fold assignment

- Training split only; `StratifiedKFold(5, shuffle=True, random_state=derive_seed(master_seed,
  "cv", "cv_folds_v1"))` over the index sorted by `image_id`.
- `folds.csv` (`image_id,label,fold`) is the source of truth (scikit-learn shuffling could change
  between versions). The manifest records seed scheme, keys and seed, master seed, the training-index
  SHA-256, the scikit-learn version and per-fold class counts.
- Validation: exactly one fold per image, folds 0–4, labels agree with the index, and per-class
  counts per fold within 1 of `n_class/5`. Modified or incompatible fold files are rejected. An
  existing compatible artifact is verified and reused, never regenerated silently.
- Duplicate/near-duplicate groups that span several folds are **reported** (inflating CV scores
  is possible). The splitting strategy is not changed; a group-aware sensitivity analysis would be
  proposed separately.

## 10. Controlled synthetic pilot (not CIFAKE)

Run on 2026-11-21 with the real CLI on a synthetic archive of 2,400 images (train 1,000 + 1,000,
test 200 + 200, 32×32 JPEG), with `n_jobs = 1`, on the reference laptop:

| Step | Wall (s) | CPU (s) | Peak RSS (MiB) |
|---|---|---|---|
| acquire (copy, CRC, extract) | 5.2 | 5.2 | 120 |
| validate | 8.1 | 2.3 | 120 |
| index | 1.2 | 1.2 | 121 |
| audit (train 2,000) | 3.2 | 3.0 | 163 |
| integrity | 0.4 | 0.4 | 120 |
| folds | 0.1 | 0.0 | 119 |

Wall time well above CPU time in `validate` suggests first-read filesystem effects (likely
antivirus scanning of freshly extracted files). This is unverified. Linear extrapolation to 120,000
images is only a rough expectation (minutes per step, a few hundred MiB peak). It will be replaced
by measurements on the real dataset. Synthetic integrity result: 0 exact overlaps, 31 of 400 test
images with candidate near matches, all caused by low-texture synthetic gradients (no copies were
planted). This illustrates why candidates require review.

## 11. Open items

1. ~~Acquire the official dataset~~ (done 2026-11-21).
2. ~~Owner review~~ — decided after PHASE 2: accepted as a documented limitation; Protocols A/B/C
   defined (`docs/experiment_protocol.md` §2b). Former item: **owner review of the cross-split overlap (§12.6)**: decide how the 378 exact train/test
   duplicates are documented and whether a separately proposed sensitivity analysis is wanted.
   The official split remains unchanged.
3. Owner decision on whether a group-aware CV sensitivity analysis should be proposed (§12.7).

## 12. Observed findings on the official dataset (2026-11-21)

All numbers below were produced by the pipeline on the real data (dataset id `1839206c1462371f`)
at commit `34dc4e6`.

### 12.1 Source and identity

| Item | Value |
|---|---|
| Source | Official Kaggle dataset, manually downloaded archive (`archive.zip`), imported with `vitgp data acquire --archive` |
| Archive SHA-256 | `1839206c1462371f5c885eda1660b448ea7abf52ee81fcc71e5e4651a4a11389` (109,625,224 bytes); confirmed independently with `sha256sum` before import; original left unchanged |
| Version metadata | Not available from a manual download (no Kaggle API metadata); dataset identity = archive SHA-256 |
| Members | 120,000 files, 110,717,853 bytes uncompressed, members digest `6f3dc3b7…10c5` |

### 12.2 Validation (status PASS)

| Split | REAL | FAKE | Format | Size | Mode |
|---|---|---|---|---|---|
| train | 50,000 | 50,000 | JPEG (100%) | 32×32 (100%) | RGB (100%) |
| test | 10,000 | 10,000 | JPEG (100%) | 32×32 (100%) | RGB (100%) |

Fatal findings: 0. Warnings: 0. Corrupted/truncated images: 0. Unexpected entries: 0. The
layout `train|test/REAL|FAKE` sits at the archive root; label map REAL = 0, FAKE = 1.

### 12.3 Exact duplicates (training split)

- 920 groups by file SHA-256 and the same 920 groups by pixel SHA-256. All are pairs (1,840
  images, 920 redundant copies).
- **All 920 groups are within the FAKE class**; 0 cross-class groups; 0 REAL exact duplicates.

### 12.4 Candidate near-duplicates (pHash Hamming ≤ 4, pre-registered)

- 1,302 candidate pairs (distance 0: 934, distance 2: 107, distance 4: 261), of which 920 are the
  exact pixel duplicates; 1,212 components covering 2,480 images (largest 11).
- 347 pairs between *distinct* pHashes: mean absolute pixel difference ranges 6.8–91.7/255
  (median 18.0); none below 2/255, 10 below 10/255.
- **6 cross-class candidate components:** a training-only visual review shows *different*
  images with similar composition (small object on a plain sky); minimum mean pixel difference
  11.6–86.0/255. **Not duplicates; pHash false positives.**
- The 10 closest non-exact pairs (all within one class; FAKE and REAL) appear visually to be
  the same source image with slight shifts or colour changes. Probable near-duplicates. This is a
  reviewer observation on 10 pairs only; the remaining candidates are unconfirmed.

### 12.5 Compression and image statistics (training split, descriptive)

- **Compression is uniform across classes:** estimated JPEG quality 75 for 100% of both classes,
  4:2:0 subsampling for all, a single quantisation table shared by both classes, median file size
  924 (REAL) vs 927 (FAKE) bytes (univariate AUC 0.518). **No compression shortcut was found.**
- **Colour/brightness differ moderately:** FAKE images are darker. Median luminance is 121.2
  (REAL) vs 111.9 (FAKE), Cohen's d = −0.39, KS 0.18, univariate AUC 0.397 (≈ 0.60
  separability). Channel means show similar differences (blue strongest: d = −0.37). Contrast
  (std) differences are small (AUC 0.52–0.54). Brightness alone carries weak, non-trivial class
  information: a potential partial shortcut to keep in mind when interpreting classifiers.

### 12.6 Cross-split integrity (procedure v1, frozen before execution; aggregate counts only)

| Count | Value |
|---|---|
| Test images with an exact (file and pixel) training match | **378** (1.89% of 20,000) |
| Test images with a candidate near match (includes exact) | 509 |
| Near-only (no pixel match) | 131 |
| Status | `OVERLAP_DETECTED_REVIEW_REQUIRED` (escalated) |

The official split was not modified. No per-image or per-class test information was viewed or
stored; test pHashes were transient. Test-index access ledger: exactly one entry
(`cross_split_integrity`, commit `34dc4e6`, clean tree). **Benchmark limitation:** final test
metrics will include ~1.9% test images that also occur in the training split.

### 12.7 Stratified 5-fold assignment (seed 925 451 915 = derive_seed(20261121, "cv", "cv_folds_v1"))

| Fold | REAL | FAKE | Total |
|---|---|---|---|
| 0 | 10,000 | 10,000 | 20,000 |
| 1 | 10,000 | 10,000 | 20,000 |
| 2 | 10,000 | 10,000 | 20,000 |
| 3 | 10,000 | 10,000 | 20,000 |
| 4 | 10,000 | 10,000 | 20,000 |

**Duplicate groups spanning folds:** 759 of 920 exact-duplicate groups (1,518 images) and 988 of
1,212 near-duplicate components (2,032 images) span more than one fold. For those images an
identical or near-identical copy can be in a fold's training partition while the other is in its
validation partition. This can make CV estimates optimistic (≈ 0.8–1% of FAKE training images
for exact copies). The approved stratified strategy is unchanged; a group-aware sensitivity
analysis would be a separate proposal.

### 12.8 Runtime and memory (reference laptop, n_jobs = 1)

| Step | Wall (s) | CPU (s) | Peak RSS (MiB) |
|---|---|---|---|
| acquire (copy + CRC + extract 120k files) | 313.3 | 296.8 | 248 |
| validate (decode 120k) | 661.4 | 106.1 | 245 |
| index (hash + decode 120k) | 50.9 | 48.9 | 262 |
| audit (train 100k) | 72.9 | 72.2 | 375 |
| integrity | 11.8 | 11.7 | 223 |
| folds | 0.3 | 0.3 | 211 |

`validate` is I/O-bound on the first read of the freshly extracted files (wall ≫ CPU).

### 12.9 Defect found and fixed during the real run

The first import failed when renaming the 120,000-file extraction staging directory
(`PermissionError [WinError 5]`, likely antivirus/indexer handles). The failure left a
consistent state (no manifest, staging removed). Fix: retrying rename with backoff
(commit `34dc4e6`, regression tests added). The second import succeeded.

### 12.10 Artifact hashes (SHA-256 of `manifest.json`)

| Artifact | Manifest SHA-256 |
|---|---|
| validation | `5d29134eebf4b82ab2a2e07b8b7cf284797cd52c3abaa5215de5811796cca92b` |
| index | `425ffa133f0aa7639c4ca64548d9817272537b9440fcba33d73eb4f71085e1d9` |
| audit | `1da7b1278090ba3e04b32fe1179d2efc98d7750ae8c8e2acb4e88830982bcfa6` |
| integrity_procedure | `0e176863c2032854c74bf350ea564a19aa0e6e3525cfa9965c5ebc9e52ca772a` |
| integrity | `c8f6b4afe12c7b6a56592b88d69f100dd3918e4d6d20c492591c2a4e7e43bc67` |
| folds | `5ee42ac4e876aa413822fec9eee2a9cead2f767350f9c7a70e5811e13ad274c9` |

Key files: `train_index.csv` `9cc95934…0e29d14`, `restricted/test_index.csv` `56de69f2…7d7bb41`,
`folds.csv` `f32fce13…cf5fe19`.
