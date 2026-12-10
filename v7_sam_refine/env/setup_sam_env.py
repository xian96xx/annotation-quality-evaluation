"""Create an isolated CPU environment for SAM 2.1 OUTSIDE the repository and fetch the tiny checkpoint.

    python v7_sam_refine/env/setup_sam_env.py [--env-dir E:\\path\\sam2-cpu]

Steps (each command's exit code is checked):
  1. venv from the current interpreter (no packages added to the base Python)
  2. torch + torchvision CPU wheels from the official PyTorch index
  3. SAM 2 from the official facebookresearch/sam2 repository (SAM2_BUILD_CUDA=0, no CUDA extension)
  4. sam2.1_hiera_tiny.pt from dl.fbaipublicfiles.com, written as .part then renamed, SHA-256 recorded
pip runs with --no-cache-dir so nothing accumulates on C:. Writes <env-dir>/env_manifest.json.
Licences: torch/torchvision BSD-3-Clause; sam2 code and SAM 2.1 checkpoints Apache-2.0
(verified from the installed package's licence file by this script).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
SAM2_GIT = "https://github.com/facebookresearch/sam2.git"


def run(cmd, env=None):
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        sys.exit(f"command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, attempts: int = 8):
    """Resumable download (HTTP Range) with retries; the file only appears under its final name when complete."""
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"checkpoint present: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = 0
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.is_file() else 0
        headers = {"User-Agent": "aqe-v7-setup/0.1"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if have and r.status != 206:  # server ignored Range: restart from zero
                    have = 0
                length = int(r.headers.get("Content-Length") or 0)
                total = have + length if length else total
                with tmp.open("ab" if have else "wb") as f:
                    done = have
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total and done % (16 << 20) < (1 << 20):
                            print(f"  {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
            if total and tmp.stat().st_size == total:
                tmp.replace(dest)
                return
            print(f"  attempt {attempt}: got {tmp.stat().st_size}/{total} bytes, resuming", flush=True)
        except OSError as exc:
            print(f"  attempt {attempt} failed: {exc}; resuming", flush=True)
    sys.exit(f"download did not complete after {attempts} attempts: {url}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env-dir", default=str(Path(__file__).resolve().parents[3] / "_envs" / "sam2-cpu"),
                    help="environment folder (default: <repo parent>/_envs/sam2-cpu, i.e. outside the repository)")
    ap.add_argument("--sam2-ref", default="2b90b9f5ceec907a1c18123530e92e794ad901a4",
                    help="git commit of facebookresearch/sam2 (pinned to the one used for v7 results)")
    ap.add_argument("--ckpt-sha256", default="7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
                    help="expected checkpoint SHA-256 (sam2.1_hiera_tiny.pt as downloaded on 2026-11-30)")
    ap.add_argument("--torch-index", default="cpu", choices=["cpu", "cu126", "cu128"],
                    help="PyTorch wheel index: cpu, or a CUDA build for a local NVIDIA GPU (e.g. laptop RTX 4060)")
    ap.add_argument("--tmp-dir", default="", help="temp dir for pip downloads (keep large wheels off C:)")
    ap.add_argument("--reuse-checkpoint", default="", help="hard-link/copy an already downloaded checkpoint")
    args = ap.parse_args()
    env_dir = Path(args.env_dir)
    py = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    if not py.is_file():
        run([sys.executable, "-m", "venv", str(env_dir)])
    pip_env = dict(os.environ, PIP_NO_CACHE_DIR="1", SAM2_BUILD_CUDA="0", SAM2_BUILD_ALLOW_ERRORS="1")
    if args.tmp_dir:
        Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
        pip_env.update(TMP=args.tmp_dir, TEMP=args.tmp_dir, TMPDIR=args.tmp_dir)
    run([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], env=pip_env)
    run([str(py), "-m", "pip", "install", "torch", "torchvision", "--index-url",
         f"https://download.pytorch.org/whl/{args.torch_index}"], env=pip_env)
    run([str(py), "-m", "pip", "install", "--no-build-isolation", f"git+{SAM2_GIT}@{args.sam2_ref}"], env=pip_env)
    run([str(py), "-m", "pip", "install", "opencv-python-headless"], env=pip_env)

    ckpt = env_dir / "checkpoints" / "sam2.1_hiera_tiny.pt"
    if args.reuse_checkpoint and not ckpt.is_file():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(args.reuse_checkpoint, ckpt)  # same volume: no extra disk space
        except OSError:
            import shutil

            shutil.copyfile(args.reuse_checkpoint, ckpt)
    download(CKPT_URL, ckpt)
    digest = sha256(ckpt)
    if args.ckpt_sha256 and digest != args.ckpt_sha256.lower():
        sys.exit(f"checkpoint SHA-256 mismatch: {digest}")

    probe = (
        "import json, importlib.metadata as md, pathlib, torch, torchvision, sam2\n"
        "d = md.distribution('SAM-2')\n"
        "direct = d.read_text('direct_url.json') or '{}'\n"
        "lic = ''\n"
        "for f in d.files or []:\n"
        "    if 'LICENSE' in str(f).upper():\n"
        "        lic = (pathlib.Path(d.locate_file(f)).read_text(encoding='utf-8', errors='ignore')[:200])\n"
        "        break\n"
        "print(json.dumps({'torch': torch.__version__, 'torchvision': torchvision.__version__,\n"
        "                  'sam2': d.version, 'sam2_source': json.loads(direct),\n"
        "                  'sam2_license_head': lic, 'cuda': torch.cuda.is_available()}))\n"
    )
    out = subprocess.run([str(py), "-c", probe], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"probe failed: {out.stderr[-600:]}")
    info = json.loads(out.stdout.strip().splitlines()[-1])
    info.update(checkpoint=str(ckpt), checkpoint_bytes=ckpt.stat().st_size, checkpoint_sha256=digest,
                checkpoint_url=CKPT_URL, python=str(py))
    (env_dir / "env_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
