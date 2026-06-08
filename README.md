# SiamBAN-ACM on Axelera Metis

End-to-end NPU pipeline for the SiamBAN-ACM tracker
([wencheng256/SiamBAN-ACM](https://github.com/wencheng256/SiamBAN-ACM)),
optionally with a clean training scaffold, opset-17 ONNX export, axcompile
glue, and both a Python and an optimized C++ runtime that hit the AIPU
ceiling.

## TL;DR

| | Python (run_npu.py) | C++ (cpp/siamban_acm_tracker) |
|---|---|---|
| End-to-end FPS, 300-frame run | **~24** | **~34** |
| Host overhead per frame | ~9 ms | **0.14 ms** (overlapped with NPU) |
| NPU coverage | 100% of trained compute | 100% of trained compute |
| Per-target stall | none (no recompile) | none |

The architectural win: SiamBAN-ACM's **Asymmetric Convolution Module** replaces
the data-dependent depthwise cross-correlation of vanilla SiamBAN with
**static-weight** convolutions. Earlier IR/LT trackers had to keep the
cross-correlation on the host CPU because `F.conv2d(search, template_features,
groups=256)` has a runtime-dependent kernel, which axcompile can't handle.
With ACM, the whole tracker — backbone, neck, xcorr, head — compiles to AIPU.

---

## How the pipeline is split

```
template image ─► [NPU] TemplateEncoder      ─► 6 base tensors (cached in host RAM)
                                                            │
search image  ─► [NPU] SearchFeatures        ─► 6 search_part tensors
                                                            │
                                              host CPU: fused = search_part_i + base_i
                                                        concat along channel + quantize
                                                            │  (in C++, 0.75 ms in AVX2)
                                              [NPU] FinalHeadGrouped ─► cls, loc
```

* `TemplateEncoder` runs **once per target**.
* `SearchFeatures` and `FinalHeadGrouped` run **every frame**.
* The host step is just six elementwise adds, a concat, and a quantize on a
  `(1, 1536, 25, 25)` tensor — there is **no recompile per target**.

---

## Repository layout

```
siamban_acm_npu/
├── README.md                  ← this file
├── model.py                   ← 3 nn.Module wrappers around SiamBAN-ACM
├── train.py                   ← training / fine-tuning (adds the forwards the public repo strips)
├── export_onnx.py             ← produces the 3 opset-17 ONNX files
├── transform_template.py      ← axcompile calibration transform for template (127x127)
├── transform_search.py        ← axcompile calibration transform for search (255x255)
├── compile.sh                 ← runs axcompile on all 3 ONNX
├── run_npu.py                 ← Python runtime + 100-frame benchmark (~24 fps)
└── cpp/
    ├── siamban_acm_tracker.cpp  ← optimized C++ runtime: AVX2 fused host step + async prefetch (~34 fps)
    └── Makefile_acm
```

The SiamBAN-ACM source must be on `PYTHONPATH`:

```bash
git clone https://github.com/wencheng256/SiamBAN-ACM.git ~/SiamBAN-ACM
export PYTHONPATH=~/SiamBAN-ACM:$PYTHONPATH
```

---

## Prerequisites

* Axelera **Voyager SDK 1.6** installed and its venv activated:

  ```bash
  source /home/ubuntu/1.6/voyager-sdk/venv/bin/activate
  ```

  Ships PyTorch ≥ 2.10 (CPU), ONNX 1.17, onnxruntime 1.17, OpenCV 4,
  `axelera.runtime` Python bindings, and `axcompile`. Export also needs
  `onnx-simplifier`:

  ```bash
  pip install onnx-simplifier
  ```

* `siamban` Python package on `PYTHONPATH` (from the SiamBAN-ACM clone above).

* A folder of representative calibration JPGs in `./cal_images/` (≥ 400 frames).
  For the IR/aerial use cases this is provided as `cal_images/` lifted from
  `ir_crop.mp4`. If you skip it, `axcompile` falls back to random calibration
  for the two image-input encoders. `final_head` always uses random
  calibration because its input is intermediate features, not images.

* For the C++ runtime: a system `g++` with AVX2/FMA, and `pkg-config`-visible
  OpenCV 4 (Voyager 1.6's apt setup already provides this).

---

## Step 0 (optional) — Train or fine-tune

The published SiamBAN-ACM repo is **inference-only**: its `ModelBuilder` has
`template()` and `track()` but no `forward()`, the BAN head has no training
forward, and the loss module is absent. `train.py` re-adds those pieces as
wrapper functions so the model trains without modifying the upstream
`siamban/` source tree.

```bash
# Single GPU / CPU (smoke test)
python train.py --cfg config.yaml \
    --pretrained pretrained_models/resnet50.model \
    --epochs 20 --batch-size 28 --base-lr 0.005

# Multi-GPU (recommended for real training)
torchrun --nproc_per_node=3 --master_port=2333 train.py --cfg config.yaml \
    --pretrained pretrained_models/resnet50.model \
    --epochs 20 --batch-size 28 --base-lr 0.005

# Fine-tune from an existing SiamBAN-ACM checkpoint (e.g. LaSOT_weight)
python train.py --cfg config.yaml --ckpt /path/to/lt.pth \
    --epochs 5 --base-lr 0.0005
```

The `--cfg` YAML uses the same schema as the SiamBAN experiments
(`siamban/experiments/siamban_r50_l234/config.yaml`). You need at least
`TRAIN.CLS_WEIGHT`, `TRAIN.LOC_WEIGHT`, `TRAIN.OUTPUT_SIZE`,
`TRAIN.SEARCH_SIZE`, `POINT.STRIDE`, and `DATASET.*` for the data loader.

Snapshots are saved to `snapshot/checkpoint_e{N}.pth` with
`{'epoch', 'state_dict', 'optimizer'}`. `export_onnx.py --ckpt
snapshot/checkpoint_eN.pth` picks them up directly.

**What `train.py` re-adds:**
* `forward()` for `DepthwiseXCorr`, `DepthwiseBAN`, `MultiBAN`, `ModelBuilder`
  (training-time variants that re-run kernel + search + bbox paths without
  caching, so backprop works batch-safe).
* BAN losses: balanced cross-entropy (cls) + IoU loss (loc, anchor-free).
* SGD + warmup + cosine schedule. Backbone frozen for the first half of training
  (matches the upstream SiamBAN convention).
* `torchrun`-style DDP autodetected via `RANK` / `LOCAL_RANK` env vars.

**Honest scope.** SOTA accuracy on a public benchmark needs the full
COCO + VID + DET + GOT10k + LaSOT mix and multi-day GPU training. This script
supports that (DDP-ready) but isn't a one-click recipe — you provide the data
configs. The most realistic use is **fine-tuning on a domain-specific dataset**
starting from a public checkpoint.

---

## Step 1 — Export the 3 ONNX files

```bash
python export_onnx.py --out-dir ./onnx
# or with a real trained checkpoint:
python export_onnx.py --ckpt /path/to/lt.pth --out-dir ./onnx
```

Produces under `./onnx/`:

| File | Shape (in / out) | Notes |
|---|---|---|
| `template_encoder_opset17.onnx` | `z (1,3,127,127)` → 6 × `(1,256,1,1)` | runs once per target |
| `search_features_opset17.onnx`  | `search (1,3,255,255)` → 6 × `(1,256,25,25)` | runs every frame |
| `final_head_grouped_opset17.onnx` | `fused (1,1536,25,25)` → `cls (1,2,25,25)`, `loc (1,4,25,25)` | runs every frame |

All three are **opset 17**, **IR v8**, **0 dynamic-weight Conv ops** — the ACM
win, made explicit by graph inspection in `export_onnx.py`.

> If your axcompile rejects opset 17, edit `export_onnx.py` to `opset_version=18` —
> the model uses no opset-17-specific ops.

### Why is `final_head_grouped` "grouped"?

The natural rewrite is `torch.split(fused, 256, dim=1)` → 6 independent
streams → `Add` at the end. axcompile's quantizer rejects this pattern with
*"core graph has several inputs that are not currently supported"*. The
grouped-conv rewrite uses a single `BatchNorm2d(1536)`, a single
`Conv2d(1536→1536, groups=6)`, etc. — mathematically equivalent to 6
per-stream chains (per-stream weights are stacked along the output-channel
dimension), but it appears to the compiler as a single linear graph that the
quantizer accepts. See `FinalHeadGrouped` in [model.py](model.py).

---

## Step 2 — Compile the 3 ONNX files to NPU

```bash
./compile.sh                  # compile all three (≈ 7–10 minutes total)
# or one at a time:
./compile.sh template
./compile.sh search_features
./compile.sh final_head
```

Outputs:

```
compiled/template/compiled_model/model.json
compiled/search_features/compiled_model/model.json
compiled/final_head/compiled_model/model.json
```

Wall-clock on the Metis host:
* template ≈ 3:38
* search_features ≈ 9:40
* final_head ≈ 0:55

---

## Step 3a — Python runtime + benchmark

```bash
python run_npu.py \
    --video /path/to/SeguimientoCoche.mp4 \
    --bbox 318,145,48,38 \
    --frames 100
```

Typical output:

```
=== 100-FRAME BENCHMARK ===
  template init on frame 0: ~6 ms
  Stage A NPU search_features: mean=~19 ms
  Stage B host add+concat+q:   mean=~9 ms      ← Python/NumPy quantize is the bottleneck
  Stage C NPU final_head:      mean=~12 ms
  -> Python FPS end-to-end:    ~24
```

---

## Step 3b — C++ runtime + benchmark (recommended)

```bash
cd cpp && make -f Makefile_acm
./siamban_acm_tracker \
    --tmpl   ../compiled/template/compiled_model/model.json \
    --sfeats ../compiled/search_features/compiled_model/model.json \
    --head   ../compiled/final_head/compiled_model/model.json \
    --video  /path/to/SeguimientoCoche.mp4 \
    --bbox   318,145,48,38 \
    --frames 300
```

Measured (300-frame run):

```
=== 300-FRAME BENCHMARK ===
  Host read+crop+quant       mean=0.14 ms  median=0.14 ms   ← overlapped with NPU
  Stage A NPU search_features mean=17.07 ms median=17.05 ms
  Stage B host fused (AVX2)   mean=0.77 ms  median=0.75 ms   ← 12× faster than NumPy
  Stage C NPU final_head      mean=11.09 ms median=10.96 ms
  per-frame compute (A+B+C):  29.07 ms
  -> end-to-end wall FPS:     34.39
```

### Optimizations in the C++ runtime

1. **AVX2-fused stage B**: int8 → fp32 → +base → fp32 → int8 in 8-channel
   SIMD strides with FMA + saturating packs. Single pass through L1 cache.
   No intermediate float buffer.
2. **`std::async` frame prefetch**: while the AIPU is busy on frame N (~28 ms),
   a worker thread reads/crops/quantizes frame N+1 (~2 ms). The prep is
   essentially free.
3. **Direct uint8-BGR → int8-NHWC quantize**: skips the Python `to_nchw` +
   quantize two-pass; one pass straight from OpenCV's HWC buffer into the
   padded NPU input layout.
4. **Pre-allocated `axrArgument` arrays** (built once at init).
5. **memset(zero_point) once per frame** on the padded output buffer, then
   write only the valid `(h, w, c)` region.
6. **Compiler flags** `-O3 -mavx2 -mfma -fno-math-errno -fno-trapping-math`
   so g++ vectorizes the scalar fallback path and uses fast FMA / nearest-
   rounding.

### Python vs C++ side-by-side

| Stage | Python (numpy) | C++ (this code) |
|---|---|---|
| Host read+crop+quant | ~2 ms | **0.14 ms** (overlapped with NPU) |
| Stage A NPU search_features | 19 ms | 17 ms |
| Stage B host fused | **9 ms** (numpy) | **0.75 ms** (AVX2) — **12× faster** |
| Stage C NPU final_head | 12 ms | 11 ms |
| **End-to-end FPS** | **24** | **34** |

### Why not 50 fps?

The hard floor is **the AIPU itself**: stage A (17 ms) + stage C (11 ms) =
28 ms of NPU compute per frame, and the AIPU runs them sequentially. Host
work is now ~1 ms; even reducing it to zero only buys ~30 ms = ~33 fps.

I tested overlapping A and C on the AIPU:

- **Split sub-devices** (A on 2 cores + C on 2 cores running concurrently):
  per-stage latency roughly doubles, so `max(A, C)` parallel ends up *worse*
  than `A + C` sequential at 4 cores each.
- **Async dispatch + queue**: doesn't help because A and C share the same
  physical AIPU front-end.

So **~34 fps on a single Metis is the AIPU-bound ceiling** for this model.
To go higher you'd need:
- A smaller architecture (ResNet18 backbone, or HIDDEN=128 instead of 256), or
- Multiple Metis chips running A and C in parallel, or
- A faster NPU.

---

## Architecture summary (what runs where)

| Op | Where | Why |
|---|---|---|
| ResNet50 backbone | NPU | dense conv — perfect for AIPU |
| AdjustAllLayer neck (1×1 conv + BN, center-crop for templates) | NPU | static-weight conv |
| ACM `conv_kernel`, `conv_search` (3×3 + BN + ReLU) | NPU | static-weight conv |
| ACM `xorr_kernel`, `xorr_search` (5×5, the formerly "data-dependent" part) | **NPU** | **static-weight conv — this is the ACM win** |
| ACM `+` (per stream: search_part + kernel_part + bbox_part) | host CPU (AVX2, 0.75 ms) | elementwise; trivial separator between the two NPU passes |
| ACM `xorr_activate` (BN + ReLU + 3×3 conv + BN + ReLU) | NPU | static-weight |
| BAN head (3×3 + BN + ReLU + 3×3) | NPU | static-weight |
| `softmax(cls_weight)`, `softmax(loc_weight)`, weighted-sum across 3 layers | NPU | baked into Conv weights / final Mul + ReduceSum |
| Score-map → bbox decoding | host CPU | depends on tracker post-processing, out of scope here |

---

## Caveats

* **Random weights by default**: `export_onnx.py` without `--ckpt` uses
  random weights. Latency numbers are real; output tensors are nonsense.
  Pass `--ckpt path/to/lt.pth` to load a trained SiamBAN-ACM checkpoint.

* **Template bbox baked at export**: `TemplateEncoder.bbox` is fixed from the
  `--bbox` flag at export time. SiamBAN-ACM's `xorr_bbox` MLP is small, but
  if your use case depends on tight bbox conditioning you should re-export
  per target. (Better fix: rewrite `TemplateEncoder.forward` to take `bbox`
  as a model input — easy on multi-input axcompile builds; the SDK 1.6
  release I tested against does not accept multi-input ONNX.)

* **Calibration data**: axcompile uses `cal_images/` only for the two
  image-input encoders. For deployable accuracy use frames from the actual
  target domain (IR for IR models, RGB for RGB).

* **Output post-processing**: `FinalHeadGrouped.forward` returns
  `cls (1,2,25,25)` and `loc (1,4,25,25)` already fused across the 3 layers
  via the baked `softmax(cls_weight)` / `softmax(loc_weight)`. If your
  training pipeline applies temperature scaling or per-target reweighting
  to those fusion weights, do it on the host after dequantizing.

* **Multi-input axcompile**: I attempted a cleaner variant where the
  template's 6 base tensors are runtime inputs to `final_head` (no host
  add/concat step). axcompile 1.6 rejects multi-input ONNX with
  `"Expected model with a single input tensor"`. The 3-stage hybrid here is
  the workaround.

---

## File reference

| File | Purpose |
|---|---|
| [model.py](model.py) | `TemplateEncoder`, `SearchFeatures`, `FinalHeadGrouped` nn.Module wrappers + `build_full_model(ckpt)` factory |
| [train.py](train.py) | Training / fine-tuning. Adds the BAN training forwards, losses, optimizer, LR schedule. DDP-ready. |
| [export_onnx.py](export_onnx.py) | One-shot export of all 3 ONNX files at opset 17 with onnx-simplifier on the final head |
| [transform_template.py](transform_template.py) | axcompile calibration transform for the 127×127 template input (raw BGR [0,255] CHW float32) |
| [transform_search.py](transform_search.py) | axcompile calibration transform for the 255×255 search input |
| [compile.sh](compile.sh) | `./compile.sh [template\|search_features\|final_head\|all]` |
| [run_npu.py](run_npu.py) | Python runtime + 100-frame benchmark |
| [cpp/siamban_acm_tracker.cpp](cpp/siamban_acm_tracker.cpp) | Optimized C++ runtime (AVX2 + async prefetch) |
| [cpp/Makefile_acm](cpp/Makefile_acm) | C++ build recipe |
