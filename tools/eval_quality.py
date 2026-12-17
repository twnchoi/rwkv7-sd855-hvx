#!/usr/bin/env python3
"""
Quantitative Quality & Speed Evaluation Harness for RWKV-7 HVX (Phase 0).

Compares SD855 Hexagon v66 CDSP output logits directly against a PyTorch FP32
reference over:
  - Suite A: 16 diverse prompts (factual, reasoning, code, multilingual/chat)
             -> Next-token Top-1/Top-5 agreement, KL(P_fp32 || P_hvx),
                Reverse KL, Cosine similarity, Logit MAE, Top-1 prob diff
  - Suite B: 2 teacher-forcing passages (English technical + Korean/code, ~64 tokens)
             -> True next-token NLL / Perplexity (FP32 vs HVX), delta-NLL,
                per-token KL-div, Top-1/Top-5 agreement
  - Speed  : Standard 4T decode/prefill/E2E benchmark on device + ION footprint.
"""
import argparse
import ast
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_DEVICE_DIR = os.environ.get("RWKV7_DEVICE_DIR", "/data/local/tmp/rwkv7_hvx")
DEFAULT_CACHE_DIR = Path(
    os.environ.get("RWKV7_EVAL_CACHE", str(Path.home() / ".cache" / "rwkv7_hvx" / "eval_cache"))
)


def adb_cmd(serial: str | None, *args: str) -> list[str]:
    base = ["adb"]
    if serial:
        base.extend(["-s", serial])
    base.extend(args)
    return base

# Suite A: 16 diverse next-token prompts
PROMPTS_SUITE_A = [
    # Factual (4)
    ("factual_eiffel", "The Eiffel Tower is in the city of"),
    ("factual_water", "At standard atmospheric pressure, pure water boils at"),
    ("factual_newton", "Isaac Newton formulated the laws of motion and universal"),
    ("factual_dna", "The double helix structure of DNA consists of four nucleotide bases:"),
    # Reasoning / Math (4)
    ("reason_math", "If a train travels at 60 kilometers per hour for 2.5 hours, the total distance is"),
    ("reason_logic", "All mammals are warm-blooded. Whales are mammals. Therefore, whales are"),
    ("reason_seq", "Consider the Fibonacci sequence: 1, 1, 2, 3, 5, 8, 13, 21,"),
    ("reason_cause", "Because the battery was completely drained, the laptop could not"),
    # Code / Technical (4)
    ("code_py", "def fibonacci(n):\n    if n <= 1:\n        return"),
    ("code_c", "int sum_array(const int *arr, int n) {\n    int total = 0;\n    for (int i = 0; i < n; ++i) {\n        total +="),
    ("code_sql", "SELECT name, age FROM users WHERE active = 1 ORDER BY"),
    ("code_http", "In HTTP, status code 404 means Not Found, while status code 200 means"),
    # Multilingual / Chat (4)
    ("chat_en", "User\u273fExplain why the sky is blue in two short sentences.\u273f\nBot\u273f<think></think"),
    ("chat_ko", "User\u273f\ub300\ud55c\ubbfc\uad6d\uc758 \uc218\ub3c4\ub294 \uc5b4\ub514\uc778\uac00\uc694?\u273f\nBot\u273f<think></think"),
    ("multi_ko", "\ub300\ud55c\ubbfc\uad6d\uc758 \uc218\ub3c4\ub294 \uc11c\uc6b8\uc774\uba70, \ud55c\uac15\uc740 \uc11c\uc6b8\uc744 \uac00\ub85c\uc9c8\ub7ec"),
    ("multi_jp", "\u65e5\u672c\u306e\u9996\u90fd\u306f\u6771\u4eac\u3067\u3042\u308a\u3001\u5bcc\u58eb\u5c71\u306f\u65e5\u672c\u3067\u6700\u3082"),
]

# Suite B: Teacher-forcing passages for exact NLL & Perplexity (vs FP32)
PASSAGES_SUITE_B = [
    (
        "tf_en_tech",
        "Quantization reduces the memory bandwidth required to stream neural network weights from DRAM. "
        "When running large language models on mobile digital signal processors, activation outliers can "
        "degrade low-bit precision unless group scaling is carefully applied.",
    ),
    (
        "tf_code_ko",
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n",
    ),
]


class RWKVWorldTokenizer:
    """Greedy longest-match RWKV World tokenizer matching src/rwkv_tokenizer.h."""

    def __init__(self, vocab_path: Path):
        self.idx2token: dict[int, bytes] = {}
        self.root: dict = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                sp1 = line.find(" ")
                sp2 = line.rfind(" ")
                if sp1 < 0 or sp2 <= sp1:
                    continue
                idx = int(line[:sp1])
                raw = ast.literal_eval(line[sp1 + 1 : sp2])
                b = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
                self.idx2token[idx] = b
                cur = self.root
                for byte in b:
                    nxt = cur.get(byte)
                    if nxt is None:
                        nxt = {}
                        cur[byte] = nxt
                    cur = nxt
                cur[-1] = idx

    def encode(self, text: str) -> list[int]:
        data = text.encode("utf-8")
        n = len(data)
        pos = 0
        ids: list[int] = []
        while pos < n:
            cur = self.root
            best_id = -1
            best_end = pos
            p = pos
            while p < n and data[p] in cur:
                cur = cur[data[p]]
                p += 1
                if -1 in cur:
                    best_id = cur[-1]
                    best_end = p
            if best_id < 0:
                pos += 1
            else:
                ids.append(best_id)
                pos = best_end
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.idx2token.get(i, b"") for i in ids).decode("utf-8", errors="replace")


class RWKV7FP32:
    """Exact PyTorch FP32 reference implementation of RWKV-7."""

    def __init__(self, pth_path: Path):
        t0 = time.time()
        raw = torch.load(str(pth_path), map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and "state_dict" in raw:
            raw = raw["state_dict"]
        sd = {k.replace("model.", "", 1) if k.startswith("model.") else k: v.float().contiguous() for k, v in raw.items()}

        self.emb = sd["emb.weight"]
        self.vocab_size, self.D = self.emb.shape
        self.ln0_w = sd["blocks.0.ln0.weight"]
        self.ln0_b = sd["blocks.0.ln0.bias"]
        self.ln_out_w = sd["ln_out.weight"]
        self.ln_out_b = sd["ln_out.bias"]
        self.head = sd["head.weight"]

        rk = sd["blocks.0.att.r_k"]
        self.H, self.N = rk.shape if rk.ndim == 2 else (self.D // 64, 64)
        self.L = len({int(k.split(".")[1]) for k in sd if k.startswith("blocks.") and k.split(".")[1].isdigit()})

        self.layers = []
        for l in range(self.L):
            p = f"blocks.{l}."
            ld = {
                "ln1_w": sd[p + "ln1.weight"],
                "ln1_b": sd[p + "ln1.bias"],
                "ln2_w": sd[p + "ln2.weight"],
                "ln2_b": sd[p + "ln2.bias"],
                "ln_x_w": sd[p + "att.ln_x.weight"],
                "ln_x_b": sd[p + "att.ln_x.bias"],
                "x_r": sd[p + "att.x_r"].reshape(-1),
                "x_w": sd[p + "att.x_w"].reshape(-1),
                "x_k": sd[p + "att.x_k"].reshape(-1),
                "x_v": sd[p + "att.x_v"].reshape(-1),
                "x_a": sd[p + "att.x_a"].reshape(-1),
                "x_g": sd[p + "att.x_g"].reshape(-1),
                "w0": sd[p + "att.w0"].reshape(-1),
                "w1": sd[p + "att.w1"],
                "w2": sd[p + "att.w2"],
                "a0": sd[p + "att.a0"].reshape(-1),
                "a1": sd[p + "att.a1"],
                "a2": sd[p + "att.a2"],
                "g1": sd[p + "att.g1"],
                "g2": sd[p + "att.g2"],
                "k_k": sd[p + "att.k_k"].reshape(-1),
                "k_a": sd[p + "att.k_a"].reshape(-1),
                "r_k": sd[p + "att.r_k"].reshape(self.H, self.N),
                "att_r": sd[p + "att.receptance.weight"],
                "att_k": sd[p + "att.key.weight"],
                "att_v": sd[p + "att.value.weight"],
                "att_o": sd[p + "att.output.weight"],
                "ffn_x_k": sd[p + "ffn.x_k"].reshape(-1),
                "ffn_k": sd[p + "ffn.key.weight"],
                "ffn_v": sd[p + "ffn.value.weight"],
            }
            if l > 0:
                ld["v0"] = sd[p + "att.v0"].reshape(-1)
                ld["v1"] = sd[p + "att.v1"]
                ld["v2"] = sd[p + "att.v2"]
            self.layers.append(ld)
        print(f"[FP32] Loaded {pth_path.name} (L={self.L}, D={self.D}, H={self.H}x{self.N}) in {time.time() - t0:.1f}s")

    def init_state(self):
        return (
            torch.zeros(self.L, self.D, dtype=torch.float32),
            torch.zeros(self.L, self.D, dtype=torch.float32),
            torch.zeros(self.L, self.H, self.N, self.N, dtype=torch.float32),
        )

    @torch.no_grad()
    def forward_one(self, token_id: int, state, compute_logits: bool = True):
        state_att_x, state_ffn_x, state_wkv = state
        D, H, N = self.D, self.H, self.N
        x = F.layer_norm(self.emb[token_id], (D,), self.ln0_w, self.ln0_b, eps=1e-5)
        v_first = None

        for l, ld in enumerate(self.layers):
            xn = F.layer_norm(x, (D,), ld["ln1_w"], ld["ln1_b"], eps=1e-5)
            xx = state_att_x[l] - xn
            state_att_x[l].copy_(xn)
            xr = xn + xx * ld["x_r"]
            xw = xn + xx * ld["x_w"]
            xk = xn + xx * ld["x_k"]
            xv = xn + xx * ld["x_v"]
            xa = xn + xx * ld["x_a"]
            xg = xn + xx * ld["x_g"]

            r = F.linear(xr, ld["att_r"])
            k = F.linear(xk, ld["att_k"])
            v = F.linear(xv, ld["att_v"])

            w = torch.exp(-0.6065306597 * torch.sigmoid(ld["w0"] + torch.tanh(xw @ ld["w1"]) @ ld["w2"]))
            a = torch.sigmoid(ld["a0"] + (xa @ ld["a1"]) @ ld["a2"])
            if l == 0:
                v_first = v.clone()
            else:
                v = v + (v_first - v) * torch.sigmoid(ld["v0"] + (xv @ ld["v1"]) @ ld["v2"])
            g = torch.sigmoid(xg @ ld["g1"]) @ ld["g2"]

            kk = F.normalize((k * ld["k_k"]).view(H, N), dim=-1, eps=1e-12)
            k_eff = (k * (1.0 + (a - 1.0) * ld["k_a"])).view(H, N)
            r_h = r.view(H, N)
            w_h = w.view(H, N)
            v_h = v.view(H, N)
            ab = a.view(H, N) * kk

            S = state_wkv[l]
            sa = (S * kk.unsqueeze(1)).sum(dim=-1, keepdim=True)
            S = S * w_h.unsqueeze(1) - sa * ab.unsqueeze(1) + v_h.unsqueeze(2) * k_eff.unsqueeze(1)
            state_wkv[l].copy_(S)
            y = (S * r_h.unsqueeze(1)).sum(dim=-1)

            y_gn = F.group_norm(y.reshape(1, D), H, ld["ln_x_w"], ld["ln_x_b"], eps=64e-5).reshape(D)
            bonus = (r_h * k_eff * ld["r_k"]).sum(dim=-1, keepdim=True)
            y_att = (y_gn + (bonus * v_h).reshape(D)) * g
            x = x + F.linear(y_att, ld["att_o"])

            xn = F.layer_norm(x, (D,), ld["ln2_w"], ld["ln2_b"], eps=1e-5)
            xk = xn + (state_ffn_x[l] - xn) * ld["ffn_x_k"]
            state_ffn_x[l].copy_(xn)
            fk = torch.relu(F.linear(xk, ld["ffn_k"]))
            fk = fk * fk
            x = x + F.linear(fk, ld["ffn_v"])

        if not compute_logits:
            return None
        xn = F.layer_norm(x, (D,), self.ln_out_w, self.ln_out_b, eps=1e-5)
        return F.linear(xn, self.head).numpy()


def build_eval_cases(tok: RWKVWorldTokenizer):
    """Build deterministic eval cases: (mode 'R'|'C', token_ids, meta_dict)."""
    cases = []
    # Suite A: 16 prompts
    for name, text in PROMPTS_SUITE_A:
        ids = tok.encode(text)
        cases.append(("R", ids, {"suite": "A", "name": name, "target": None}))
    # Suite B: teacher forcing passages
    for name, text in PASSAGES_SUITE_B:
        ids = tok.encode(text)
        # Predict ids[i+1] after feeding ids[i]
        for i in range(len(ids) - 1):
            mode = "R" if i == 0 else "C"
            cases.append((mode, [ids[i]], {"suite": "B", "name": name, "step": i, "target": ids[i + 1]}))
    return cases


def compute_or_load_fp32(
    model_size: str, pth_path: Path, cases: list, cache_dir: Path, force_recompute: bool = False
) -> tuple[np.ndarray, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{model_size}_fp32_logits.npy"
    raw_file = cache_dir / f"{model_size}_fp32_logits.f32"
    meta_file = cache_dir / f"{model_size}_fp32_meta.json"
    sig = [[m, ids] for m, ids, _ in cases]
    if not force_recompute and cache_file.exists() and meta_file.exists():
        try:
            cached_meta = json.loads(meta_file.read_text())
            if cached_meta.get("sig") == sig and cached_meta.get("pth") == str(pth_path):
                arr = np.load(cache_file)
                if not raw_file.exists() or raw_file.stat().st_size != arr.nbytes:
                    arr.astype("<f4", copy=False).tofile(raw_file)
                print(f"[FP32] Loaded cached reference logits {arr.shape} from {cache_file}")
                return arr, raw_file
        except Exception:
            pass

    model = RWKV7FP32(pth_path)
    state = model.init_state()
    out = np.zeros((len(cases), model.vocab_size), dtype=np.float32)
    t0 = time.time()
    for idx, (mode, ids, _) in enumerate(cases):
        if mode == "R":
            state = model.init_state()
        for k, tid in enumerate(ids):
            need = (k == len(ids) - 1)
            lg = model.forward_one(tid, state, compute_logits=need)
            if need:
                out[idx] = lg
        if (idx + 1) % 20 == 0 or idx == len(cases) - 1:
            print(f"[FP32] Evaluated {idx + 1}/{len(cases)} cases ({time.time() - t0:.1f}s)")

    np.save(cache_file, out)
    out.astype("<f4", copy=False).tofile(raw_file)
    meta_file.write_text(json.dumps({"pth": str(pth_path), "sig": sig}))
    print(f"[FP32] Saved cache to {cache_file}")
    return out, raw_file


def ensure_ref_on_device(
    raw_file: Path, model_size: str, device_dir: str, cache_dir: Path, serial: str | None = None
) -> str:
    dev = device_dir.rstrip("/")
    remote_ref = f"{dev}/ref_{model_size}.f32"
    remote_part = f"{dev}/_ref_part.bin"
    expected_sz = raw_file.stat().st_size

    def remote_size() -> int:
        chk = subprocess.run(
            adb_cmd(serial, "shell", f"stat -c %s {remote_ref} 2>/dev/null || echo 0"),
            capture_output=True, text=True, check=True
        )
        try:
            return int(chk.stdout.strip())
        except ValueError:
            return 0

    cur_sz = remote_size()
    if cur_sz == expected_sz:
        print(f"[ADB] Reusing on-device ref logits {remote_ref} ({expected_sz / 1048576:.1f} MiB)")
        return remote_ref

    chunk_sz = 2 * 1024 * 1024
    data = raw_file.read_bytes()
    if cur_sz > expected_sz or (cur_sz % chunk_sz) != 0:
        subprocess.run(adb_cmd(serial, "shell", f"rm -f {remote_ref}"), check=True)
        cur_sz = 0
    print(f"[ADB] Uploading {raw_file.name} ({expected_sz / 1048576:.1f} MiB, resume@{cur_sz / 1048576:.1f} MiB) in 2 MiB chunks...")

    tmp_chunk = cache_dir / "_tmp_ref_chunk.bin"
    for off in range(cur_sz, len(data), chunk_sz):
        part = data[off : off + chunk_sz]
        tmp_chunk.write_bytes(part)
        for attempt in range(3):
            try:
                subprocess.run(adb_cmd(serial, "push", str(tmp_chunk), remote_part), check=True, capture_output=True)
                subprocess.run(adb_cmd(serial, "shell", f"cat {remote_part} >> {remote_ref}"), check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                time.sleep(1.0)
        time.sleep(0.15)
    subprocess.run(adb_cmd(serial, "shell", f"rm -f {remote_part}"), check=True)
    if tmp_chunk.exists():
        tmp_chunk.unlink()
    assert remote_size() == expected_sz, f"Remote ref size mismatch: {remote_size()} != {expected_sz}"
    return remote_ref


def run_device_eval_on_device_ref(
    device_dir: str, device_model_dir: str, cases: list, remote_ref: str,
    threads: int, cache_dir: Path, serial: str | None = None,
) -> tuple[dict, float]:
    dev = device_dir.rstrip("/")
    local_cases = cache_dir / "eval_cases.txt"
    cache_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    for m, ids, meta in cases:
        tgt = meta["target"] if meta["target"] is not None else -1
        lines.append(f"{m} T{tgt} " + " ".join(str(x) for x in ids))
    local_cases.write_text("\n".join(lines) + "\n")

    remote_cases = f"{dev}/eval_cases.txt"
    subprocess.run(adb_cmd(serial, "push", str(local_cases), remote_cases), check=True, capture_output=True)
    cmd = (
        f"cd {dev} && "
        f"export LD_LIBRARY_PATH={dev}:/vendor/lib64 && "
        f"export ADSP_LIBRARY_PATH='{dev};/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' && "
        f"./rwkv7_cli --model-dir {device_model_dir} --threads {threads} "
        f"--eval-cases {remote_cases} "
        f"--ref-logits {remote_ref}"
    )
    res = subprocess.run(adb_cmd(serial, "shell", cmd), check=True, text=True, capture_output=True)

    rows = []
    ion_mib = 0.0
    for line in res.stdout.splitlines():
        if line.startswith("CASE "):
            parts = line.split()
            rows.append({
                "idx": int(parts[1]),
                "top1_p": int(parts[2]),
                "top1_q": int(parts[3]),
                "hvx1_in_p5": int(parts[4]),
                "p1_in_q5": int(parts[5]),
                "kl_pq": float(parts[6]),
                "kl_qp": float(parts[7]),
                "cos": float(parts[8]),
                "mae": float(parts[9]),
                "nll_p": float(parts[10]),
                "nll_q": float(parts[11]),
            })
        else:
            print(line)
            if m := re.search(r"ION\s+([0-9.]+)\s+MiB", line):
                ion_mib = float(m.group(1))

    if len(rows) != len(cases):
        raise RuntimeError(f"Expected {len(cases)} CASE lines, got {len(rows)}")

    kl_pq = np.array([r["kl_pq"] for r in rows], dtype=np.float64)
    kl_qp = np.array([r["kl_qp"] for r in rows], dtype=np.float64)
    top1_match = np.array([1.0 if r["top1_p"] == r["top1_q"] else 0.0 for r in rows], dtype=np.float64)
    top5_match = np.array([float(r["hvx1_in_p5"]) for r in rows], dtype=np.float64)
    fp32_in_hvx5 = np.array([float(r["p1_in_q5"]) for r in rows], dtype=np.float64)
    cos = np.array([r["cos"] for r in rows], dtype=np.float64)
    mae = np.array([r["mae"] for r in rows], dtype=np.float64)

    idx_a = [i for i, (_, _, meta) in enumerate(cases) if meta["suite"] == "A"]
    idx_b = [i for i, (_, _, meta) in enumerate(cases) if meta["suite"] == "B"]
    nll_fp32 = np.array([rows[i]["nll_p"] for i in idx_b], dtype=np.float64)
    nll_hvx = np.array([rows[i]["nll_q"] for i in idx_b], dtype=np.float64)

    def agg(idxs):
        return {
            "count": len(idxs),
            "kl_pq_mean": float(np.mean(kl_pq[idxs])),
            "kl_pq_median": float(np.median(kl_pq[idxs])),
            "kl_pq_max": float(np.max(kl_pq[idxs])),
            "kl_qp_mean": float(np.mean(kl_qp[idxs])),
            "top1_match": float(np.mean(top1_match[idxs])),
            "hvx1_in_fp32_top5": float(np.mean(top5_match[idxs])),
            "fp32_1_in_hvx_top5": float(np.mean(fp32_in_hvx5[idxs])),
            "logit_cos": float(np.mean(cos[idxs])),
            "logit_mae": float(np.mean(mae[idxs])),
        }

    metrics = {
        "suite_A": agg(idx_a),
        "suite_B": agg(idx_b),
        "all": agg(list(range(len(cases)))),
        "tf_nll_fp32": float(np.mean(nll_fp32)),
        "tf_nll_hvx": float(np.mean(nll_hvx)),
        "tf_delta_nll": float(np.mean(nll_hvx) - np.mean(nll_fp32)),
        "tf_ppl_fp32": float(math.exp(float(np.mean(nll_fp32)))),
        "tf_ppl_hvx": float(math.exp(float(np.mean(nll_hvx)))),
        "suite_A_details": [
            {
                "name": cases[i][2]["name"],
                "kl_pq": round(float(kl_pq[i]), 5),
                "top1_match": bool(top1_match[i]),
                "fp32_top1": rows[i]["top1_p"],
                "hvx_top1": rows[i]["top1_q"],
                "cos": round(float(cos[i]), 6),
                "mae": round(float(mae[i]), 4),
            }
            for i in idx_a
        ],
    }
    return metrics, ion_mib


def run_device_speed(
    device_dir: str, device_model_dir: str, threads: int,
    device_vocab: str | None = None, serial: str | None = None,
) -> dict:
    dev = device_dir.rstrip("/")
    vocab_arg = f"--vocab {device_vocab} " if device_vocab else ""
    cmd = (
        f"cd {dev} && "
        f"export LD_LIBRARY_PATH={dev}:/vendor/lib64 && "
        f"export ADSP_LIBRARY_PATH='{dev};/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' && "
        f"./rwkv7_cli --model-dir {device_model_dir} {vocab_arg}--chat-fast "
        "--prompt 'Explain why the sky is blue in two short sentences.' "
        f"--max-tokens 24 --temp 0.0 --threads {threads}"
    )
    res = subprocess.run(adb_cmd(serial, "shell", cmd), check=True, text=True, capture_output=True)
    out = res.stdout
    info = {}
    if m := re.search(r"Loaded\s*:\s*([0-9.]+)\s*MiB ION", out):
        info["ion_mib"] = float(m.group(1))
    if m := re.search(r"Prefill\s*:\s*\d+\s*tok in\s*([0-9.]+)\s*ms\s*\(([0-9.]+)\s*tok/s,\s*([0-9.]+)\s*ms/tok\)", out):
        info["prefill_tok_s"] = float(m.group(2))
        info["prefill_ms_tok"] = float(m.group(3))
    if m := re.search(r"Decode\s*:\s*\d+\s*tok\s*\(\d+\s*steps\)\s*in\s*([0-9.]+)\s*ms\s*\(([0-9.]+)\s*tok/s,\s*([0-9.]+)\s*ms/tok\)", out):
        info["decode_tok_s"] = float(m.group(2))
        info["decode_ms_tok"] = float(m.group(3))
    if m := re.search(r"E2E\s*([0-9.]+)\s*tok/s", out):
        info["e2e_tok_s"] = float(m.group(1))
    if m := re.search(r"Profile \(ms/tok\):\s*(.+)", out):
        info["profile"] = m.group(1).strip()
    if m := re.search(r"--- Output ---\n(.*?)\n--------------", out, re.S):
        info["sample_output"] = m.group(1).strip()
    return info


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    mx = np.max(x64, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(x64 - mx), axis=-1, keepdims=True))
    return x64 - lse


def compute_metrics(fp32_logits: np.ndarray, hvx_logits: np.ndarray, cases: list) -> dict:
    assert fp32_logits.shape == hvx_logits.shape
    lsm_p = log_softmax_np(fp32_logits)
    lsm_q = log_softmax_np(hvx_logits)
    p = np.exp(lsm_p)
    q = np.exp(lsm_q)

    # KL(P || Q) and KL(Q || P) per case
    kl_pq = np.sum(p * (lsm_p - lsm_q), axis=-1)
    kl_qp = np.sum(q * (lsm_q - lsm_p), axis=-1)

    top1_p = np.argmax(fp32_logits, axis=-1)
    top1_q = np.argmax(hvx_logits, axis=-1)
    top1_match = (top1_p == top1_q).astype(np.float64)

    top5_p = np.argpartition(fp32_logits, -5, axis=-1)[:, -5:]
    top5_match = np.array([1.0 if top1_q[i] in top5_p[i] else 0.0 for i in range(len(cases))], dtype=np.float64)
    # Also check if FP32 top-1 is inside HVX top-5
    top5_q = np.argpartition(hvx_logits, -5, axis=-1)[:, -5:]
    fp32_in_hvx5 = np.array([1.0 if top1_p[i] in top5_q[i] else 0.0 for i in range(len(cases))], dtype=np.float64)

    # Cosine similarity & MAE in float64
    f64 = fp32_logits.astype(np.float64)
    h64 = hvx_logits.astype(np.float64)
    cos = np.sum(f64 * h64, axis=-1) / (np.linalg.norm(f64, axis=-1) * np.linalg.norm(h64, axis=-1) + 1e-12)
    mae = np.mean(np.abs(f64 - h64), axis=-1)

    idx_a = [i for i, (_, _, meta) in enumerate(cases) if meta["suite"] == "A"]
    idx_b = [i for i, (_, _, meta) in enumerate(cases) if meta["suite"] == "B"]

    # Teacher-forcing NLL & PPL on Suite B
    nll_fp32 = np.array([-lsm_p[i, cases[i][2]["target"]] for i in idx_b], dtype=np.float64)
    nll_hvx = np.array([-lsm_q[i, cases[i][2]["target"]] for i in idx_b], dtype=np.float64)

    def agg(idxs):
        return {
            "count": len(idxs),
            "kl_pq_mean": float(np.mean(kl_pq[idxs])),
            "kl_pq_median": float(np.median(kl_pq[idxs])),
            "kl_pq_max": float(np.max(kl_pq[idxs])),
            "kl_qp_mean": float(np.mean(kl_qp[idxs])),
            "top1_match": float(np.mean(top1_match[idxs])),
            "hvx1_in_fp32_top5": float(np.mean(top5_match[idxs])),
            "fp32_1_in_hvx_top5": float(np.mean(fp32_in_hvx5[idxs])),
            "logit_cos": float(np.mean(cos[idxs])),
            "logit_mae": float(np.mean(mae[idxs])),
        }

    res = {
        "suite_A": agg(idx_a),
        "suite_B": agg(idx_b),
        "all": agg(list(range(len(cases)))),
        "tf_nll_fp32": float(np.mean(nll_fp32)),
        "tf_nll_hvx": float(np.mean(nll_hvx)),
        "tf_delta_nll": float(np.mean(nll_hvx) - np.mean(nll_fp32)),
        "tf_ppl_fp32": float(math.exp(float(np.mean(nll_fp32)))),
        "tf_ppl_hvx": float(math.exp(float(np.mean(nll_hvx)))),
        "suite_A_details": [
            {
                "name": cases[i][2]["name"],
                "kl_pq": round(float(kl_pq[i]), 5),
                "top1_match": bool(top1_match[i]),
                "fp32_top1": int(top1_p[i]),
                "hvx_top1": int(top1_q[i]),
                "cos": round(float(cos[i]), 6),
                "mae": round(float(mae[i]), 4),
            }
            for i in idx_a
        ],
    }
    return res


def main():
    env_vocab = os.environ.get("RWKV7_VOCAB")
    env_pth = os.environ.get("RWKV7_PTH")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", choices=["0.1b", "0.4b", "1.5b"], required=True)
    ap.add_argument("--pth", type=Path, default=Path(env_pth) if env_pth else None, help="Reference FP32 .pth checkpoint (or RWKV7_PTH)")
    ap.add_argument("--device-dir", type=str, default=DEFAULT_DEVICE_DIR, help="Remote runtime directory (or RWKV7_DEVICE_DIR)")
    ap.add_argument("--device-model-dir", type=str, default=None, help="Remote packed model directory")
    ap.add_argument("--device-vocab", type=str, default=None, help="Remote vocab path for speed check")
    ap.add_argument("--vocab", type=Path, default=Path(env_vocab) if env_vocab else None, help="Local RWKV vocab file (or RWKV7_VOCAB)")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local FP32 reference cache directory (or RWKV7_EVAL_CACHE)")
    ap.add_argument("--serial", type=str, default=os.environ.get("ANDROID_SERIAL"), help="ADB device serial (or ANDROID_SERIAL)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", type=str, default="eval")
    ap.add_argument("--force-fp32", action="store_true")
    ap.add_argument("--only-fp32", action="store_true")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--save-json", type=Path, default=None)
    args = ap.parse_args()

    if args.pth is None:
        ap.error("--pth (or RWKV7_PTH) is required.")
    if args.vocab is None:
        ap.error("--vocab (or RWKV7_VOCAB) is required.")

    pth_path = args.pth
    dev_dir = args.device_model_dir or f"{args.device_dir.rstrip('/')}/models/{args.model_size}"

    tok = RWKVWorldTokenizer(args.vocab)
    cases = build_eval_cases(tok)
    n_a = sum(1 for _, _, m in cases if m["suite"] == "A")
    n_b = sum(1 for _, _, m in cases if m["suite"] == "B")
    print(f"=== RWKV-7 Quality Eval [{args.model_size} | {args.tag}] : Suite A={n_a} prompts, Suite B={n_b} TF steps ===")

    _, raw_ref = compute_or_load_fp32(
        args.model_size, pth_path, cases, cache_dir=args.cache_dir, force_recompute=args.force_fp32
    )
    if args.only_fp32:
        print("[FP32] Done (--only-fp32).")
        return
    remote_ref = ensure_ref_on_device(
        raw_ref, args.model_size, device_dir=args.device_dir, cache_dir=args.cache_dir, serial=args.serial
    )
    metrics, ion_mib = run_device_eval_on_device_ref(
        args.device_dir, dev_dir, cases, remote_ref, args.threads, cache_dir=args.cache_dir, serial=args.serial
    )
    metrics["model_size"] = args.model_size
    metrics["tag"] = args.tag
    metrics["ion_mib"] = ion_mib

    if not args.skip_speed:
        metrics["speed"] = run_device_speed(
            args.device_dir, dev_dir, args.threads, device_vocab=args.device_vocab, serial=args.serial
        )

    a = metrics["suite_A"]
    b = metrics["suite_B"]
    al = metrics["all"]
    print("\n--- Quality vs PyTorch FP32 ---")
    print(f"  All ({al['count']} steps) : KL(P||Q)={al['kl_pq_mean']:.5f} (med={al['kl_pq_median']:.5f}, max={al['kl_pq_max']:.5f}) | "
          f"Top-1={al['top1_match']*100:.2f}% | Top-5={al['hvx1_in_fp32_top5']*100:.2f}% | "
          f"Cos={al['logit_cos']:.6f} | MAE={al['logit_mae']:.4f}")
    print(f"  Suite A ({a['count']}p) : KL(P||Q)={a['kl_pq_mean']:.5f} | Top-1={a['top1_match']*100:.2f}% | "
          f"Top-5={a['hvx1_in_fp32_top5']*100:.2f}% | Cos={a['logit_cos']:.6f} | MAE={a['logit_mae']:.4f}")
    print(f"  Suite B ({b['count']}t) : KL(P||Q)={b['kl_pq_mean']:.5f} | Top-1={b['top1_match']*100:.2f}% | "
          f"NLL FP32={metrics['tf_nll_fp32']:.5f} -> HVX={metrics['tf_nll_hvx']:.5f} (dNLL={metrics['tf_delta_nll']:+.5f}) | "
          f"PPL {metrics['tf_ppl_fp32']:.3f} -> {metrics['tf_ppl_hvx']:.3f}")

    if "speed" in metrics:
        sp = metrics["speed"]
        print("\n--- Device Speed (4T) ---")
        print(f"  ION={sp.get('ion_mib', ion_mib):.2f} MiB | Prefill={sp.get('prefill_tok_s', 0):.2f} tok/s ({sp.get('prefill_ms_tok', 0):.2f} ms/tok) | "
              f"Decode={sp.get('decode_tok_s', 0):.2f} tok/s ({sp.get('decode_ms_tok', 0):.2f} ms/tok) | E2E={sp.get('e2e_tok_s', 0):.2f} tok/s")
        if "profile" in sp:
            print(f"  Profile : {sp['profile']}")
        if "sample_output" in sp:
            print(f"  Output  : {sp['sample_output'][:160]!r}")

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"\nSaved JSON report -> {args.save_json}")


if __name__ == "__main__":
    main()
