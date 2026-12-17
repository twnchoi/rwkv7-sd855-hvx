# rwkv7-sd855-hvx

Native RWKV-7 (0.1B / 0.4B / 1.5B) inference engine for Qualcomm Snapdragon 855 (Hexagon 690 V66 CDSP, 128B HVX × 2, 4 HMT) over FastRPC Unsigned PD on stock unrooted Android devices.

## Core Optimizations

- **W4NF4 (`C1f`) via `vlut32` (4.25 bpp)**: 64-element group 4-bit NF4 codebook unpacked with `Q6_Vb_vlut32_VbVbI` (`.rodata` 128B-aligned table) plus per-group `uint8` scale and 8-bit zero point in `[M/32, K/128, 17×128B]` blocks, hiding unpack latency inside DRAM bandwidth with zero vector register spills (`vmem(r29)==0`).
- **Offline Zero-Cost AWQ + `act-order` GPTQ**: Sequential layer-wise calibration on a 4,710-token 5-domain corpus (`en`/`ko`/`ja`/`py`/`sql`, 0 shared 6-grams with eval), absorbing conservative AWQ (`max_ratio=2.0`) scales into LayerNorm/`g2`/`ffn_k` row scales at zero runtime cost.
- **`B=8` / `B=4` Chunked Prefill + 128B L1D Cache Coloring**: True 1-pass `B=8` W4NF4/W8-LoRA GEMM with `+128 B` per-token scratch stride padding to avoid 4-way 16 KiB L1D set aliasing and interleaved `x_pack`/`m_pack` inputs (`B=1` bit-identical Step-0 logits).
- **K-Split 4T Balancing & Branchless FP32 Epilogues**: K-axis 4-thread splitting for small-`M` LoRA projections (`M/32 < 4`) with cache-colored partial buffers, plus 4× unrolled `sfrecipa` + 2 NR / minimax FP32 epilogues.
- **On-Device Footprint**: Block-exponent `int32` HVX WKV-7 state kernel, CSR-compressed RWKV World trie tokenizer (`2.61 MiB`), hot-weight-first uncached ION superpage placement, and 18 startup integer `max_diff==0` + WKV-7 100-step self-tests.

## Benchmarks (LG G8 `LM-G820N`, Snapdragon 855, 4T)

Measured on stock Android 12 (Linux 4.14.190, 5.33 GiB RAM), screen awake, `--temp 0.0`. Accuracy columns report the **remaining gap vs. PyTorch FP32** across 107 on-device `double`-precision evaluation steps (Suite A: 16 prompts, Suite B: 91 teacher-forcing steps; `am_kill = 0` for all rows).

| Model / Config | ION | Prefill (128t) | Decode (4T) | Top-1 Mismatch | Top-5 Mismatch | All KL (med / max) | Logit MAE | PPL Gap (vs FP32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1.5B C1f (`W4NF4`, `Head=W8`)** | 937.07 MiB | 48.61 tok/s | 11.75–12.15 tok/s | 8 / 107 (7.48%) | 0 / 107 | 0.05411 (0.0306 / 0.501) | 0.7488 | +0.420 (7.842 → 8.262) |
| **1.5B C1f (`W4NF4`, `Head=W4NF4`)** | 877.07 MiB | 48.83 tok/s | 12.77 tok/s | 10 / 107 (9.35%) | 0 / 107 | 0.06722 (0.0534 / 0.445) | 0.9182 | +0.468 (7.842 → 8.310) |
| **1.5B Full W8A8 (Quality Ref)** | 1,475.39 MiB | 7.61 tok/s | 7.15 tok/s | 1 / 107 (0.93%) | 0 / 107 | 0.02418 (0.0058 / 0.755) | 0.3369 | +0.064 (7.842 → 7.906) |
| **0.1B W4 (Small / Peak Speed)** | 126.76 MiB | 135.76 tok/s | 106.54 tok/s | — | — | — | — | — |

## Build

Prerequisites: Qualcomm Hexagon SDK 5.5.x (Hexagon Tools `8.7.06`), Android NDK (r25c/r26c), Linux host (`cmake`, `ninja`, `libtinfo5`, Python 3.10+, `adb`).

```bash
# Unset HEXAGON_SDK_ROOT before sourcing so setup_sdk_env.source configures PATH and tools
unset HEXAGON_SDK_ROOT
export ANDROID_NDK_ROOT=/path/to/android-ndk-r26c
export ANDROID_ROOT_DIR="$ANDROID_NDK_ROOT"
source /path/to/Hexagon_SDK/5.5.7.0/setup_sdk_env.source

# Build Hexagon v66 CDSP skeleton (generates FastRPC skel/stub from inc/rwkv7_hvx.idl via qaic)
build_cmake hexagon DSP_ARCH=v66 BUILD=ReleaseG

# Build Android ARM64 CLI and FastRPC stub (HLOS_ARCH=64 is required)
build_cmake android HLOS_ARCH=64 BUILD=ReleaseG
```

Outputs:
- `hexagon_ReleaseG_toolv87_v66/ship/librwkv7_hvx_skel.so`
- `android_ReleaseG_aarch64/ship/librwkv7_hvx.so`
- `android_ReleaseG_aarch64/ship/rwkv7_cli`

## Pack Model

Install Python dependencies and download the official RWKV World vocabulary (`Apache-2.0`):

```bash
pip install -r requirements.txt
mkdir -p vocab
curl -L -o vocab/rwkv_vocab_v20230424.txt \
  https://raw.githubusercontent.com/BlinkDL/ChatRWKV/main/tokenizer/rwkv_vocab_v20230424.txt

# Verify packer bit-exactness and K=8192 int32 overflow bounds
python3 tools/pack_rwkv7_hvx.py --self-test

# Pack 1.5B C1f (Head=W8, 937 MiB ION; use --head-dtype w4nf4 for 877 MiB / 12.77 tok/s)
python3 tools/pack_rwkv7_hvx.py \
  --model /path/to/rwkv7-g1n-1.5b.pth \
  --out-dir packed_1.5b_c1f \
  --body-dtype w4nf4 \
  --head-dtype w8 \
  --chunk-mib 256 \
  --calib-mode awq-gptq \
  --vocab vocab/rwkv_vocab_v20230424.txt
```

## Run on Device

```bash
DEVICE_DIR=/data/local/tmp/rwkv7_hvx
adb shell "mkdir -p $DEVICE_DIR/models"

adb push hexagon_ReleaseG_toolv87_v66/ship/librwkv7_hvx_skel.so "$DEVICE_DIR/"
adb push android_ReleaseG_aarch64/ship/librwkv7_hvx.so "$DEVICE_DIR/"
adb push android_ReleaseG_aarch64/ship/rwkv7_cli "$DEVICE_DIR/"
adb push vocab/rwkv_vocab_v20230424.txt "$DEVICE_DIR/models/"

# Push packed weights (use tools/adb_push_safe.py on WSL2 usbipd for chunked resume)
python3 tools/adb_push_safe.py packed_1.5b_c1f "$DEVICE_DIR/models/1.5b_c1f"

# Run G1n chat inference (--chat for <think>, --chat-fast for empty think, --raw for plain completion)
adb shell "cd $DEVICE_DIR && \
  export LD_LIBRARY_PATH=$DEVICE_DIR:/vendor/lib64 && \
  export ADSP_LIBRARY_PATH='$DEVICE_DIR;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' && \
  ./rwkv7_cli --model-dir $DEVICE_DIR/models/1.5b_c1f --vocab $DEVICE_DIR/models/rwkv_vocab_v20230424.txt \
    --chat-fast --prompt 'Explain why the sky is blue in two short sentences.' \
    --max-tokens 64 --temp 0.0 --threads 4"
```

Optional quantitative evaluation against PyTorch FP32:

```bash
python3 tools/eval_quality.py \
  --model-size 1.5b \
  --pth /path/to/rwkv7-g1n-1.5b.pth \
  --vocab vocab/rwkv_vocab_v20230424.txt \
  --device-dir /data/local/tmp/rwkv7_hvx \
  --device-model-dir /data/local/tmp/rwkv7_hvx/models/1.5b_c1f
```

## Limitations

- `int32` group accumulators enforce `d_model <= 8192` and `ffn_dim <= 8192` (supports 0.1B, 0.4B, and 1.5B checkpoints; 2.9B with `F=10240` is not enabled in v1.0).
- On Linux 4.14 `adsprpc`, buffers are mapped per FastRPC call; use `--stream-chunk 0` (default) for peak throughput or `--stream-chunk 8` for incremental output.

## License & Third-Party Notices

- Project source code is licensed under the [MIT License](LICENSE).
- **Qualcomm Hexagon SDK 5.5.x**: Required separately to build; no SDK headers, binaries, or generated artifacts are redistributed in this repository.
- **RWKV-7 Checkpoints & `rwkv_vocab_v20230424.txt`**: By BlinkDL / RWKV Foundation, licensed under the Apache-2.0 License.
