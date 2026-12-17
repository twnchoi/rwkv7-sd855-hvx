#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Safe chunked adb push for large files over WSL2 usbipd (with resume & retry)."""
import argparse
import os
import posixpath
import subprocess
import tempfile
import time
from pathlib import Path


def adb_cmd(serial: str | None, *args: str) -> list[str]:
    base = ["adb"]
    if serial:
        base.extend(["-s", serial])
    base.extend(args)
    return base


def remote_size(remote_path: str, serial: str | None = None) -> int:
    res = subprocess.run(
        adb_cmd(serial, "shell", f"stat -c %s {remote_path} 2>/dev/null || echo 0"),
        capture_output=True, text=True, check=True,
    )
    try:
        return int(res.stdout.strip())
    except ValueError:
        return 0


def push_file_safe(
    local_path: Path,
    remote_path: str,
    chunk_mib: int = 4,
    remote_tmp: str | None = None,
    serial: str | None = None,
) -> None:
    expected = local_path.stat().st_size
    if expected <= chunk_mib * 1024 * 1024:
        subprocess.run(adb_cmd(serial, "push", str(local_path), remote_path), check=True)
        return

    chunk_sz = chunk_mib * 1024 * 1024
    cur = remote_size(remote_path, serial=serial)
    if cur == expected:
        print(f"  [skip] {remote_path} already matches size ({expected / 1048576:.2f} MiB)")
        return
    if cur > expected or (cur % chunk_sz) != 0:
        subprocess.run(adb_cmd(serial, "shell", f"rm -f {remote_path}"), check=True)
        cur = 0

    t0 = time.time()
    if remote_tmp:
        tmp_remote = remote_tmp
    else:
        parent = posixpath.dirname(remote_path.rstrip("/")) or os.environ.get(
            "RWKV7_DEVICE_DIR", "/data/local/tmp/rwkv7_hvx"
        )
        tmp_remote = posixpath.join(parent, "._safe_part.bin")

    print(f"  [push] {local_path.name} -> {remote_path} ({expected / 1048576:.2f} MiB, resume@{cur / 1048576:.1f} MiB)")
    with tempfile.TemporaryDirectory(prefix="rwkv7_adb_push_") as tmp_dir:
        tmp_local = Path(tmp_dir) / "chunk.bin"
        with open(local_path, "rb") as f:
            f.seek(cur)
            off = cur
            while off < expected:
                part = f.read(chunk_sz)
                if not part:
                    break
                tmp_local.write_bytes(part)
                for attempt in range(4):
                    try:
                        subprocess.run(
                            adb_cmd(serial, "push", str(tmp_local), tmp_remote),
                            check=True, capture_output=True,
                        )
                        subprocess.run(
                            adb_cmd(serial, "shell", f"cat {tmp_remote} >> {remote_path}"),
                            check=True,
                        )
                        break
                    except subprocess.CalledProcessError:
                        if attempt == 3:
                            raise
                        time.sleep(1.5)
                off += len(part)
                time.sleep(0.08)

    subprocess.run(adb_cmd(serial, "shell", f"rm -f {tmp_remote}"), check=True)
    final_sz = remote_size(remote_path, serial=serial)
    assert final_sz == expected, f"Size mismatch for {remote_path}: {final_sz} != {expected}"
    dt = time.time() - t0
    print(f"  [done] {local_path.name} ({expected / 1048576:.2f} MiB in {dt:.1f}s, {(expected - cur) / 1048576 / max(dt, 0.01):.1f} MiB/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="Local file or model directory")
    ap.add_argument("dst", type=str, help="Remote file or directory path")
    ap.add_argument("--chunk-mib", type=int, default=4)
    ap.add_argument("--remote-tmp", type=str, default=None, help="Remote scratch file path for chunked append")
    ap.add_argument("--serial", type=str, default=os.environ.get("ANDROID_SERIAL"), help="ADB device serial (or ANDROID_SERIAL)")
    ap.add_argument("--force", action="store_true", help="Overwrite remote files even if size matches")
    args = ap.parse_args()

    if args.src.is_dir():
        subprocess.run(adb_cmd(args.serial, "shell", f"mkdir -p {args.dst}"), check=True)
        for name in ("model.meta", "w0.bin", "w1.bin", "w2.bin", "w3.bin"):
            fp = args.src / name
            if fp.exists():
                rpath = f"{args.dst.rstrip('/')}/{name}"
                if args.force:
                    subprocess.run(adb_cmd(args.serial, "shell", f"rm -f {rpath}"), check=True)
                push_file_safe(fp, rpath, chunk_mib=args.chunk_mib, remote_tmp=args.remote_tmp, serial=args.serial)
    else:
        if args.force:
            subprocess.run(adb_cmd(args.serial, "shell", f"rm -f {args.dst}"), check=True)
        push_file_safe(args.src, args.dst, chunk_mib=args.chunk_mib, remote_tmp=args.remote_tmp, serial=args.serial)


if __name__ == "__main__":
    main()
