"""PanoUAV-AntiUAV-V1 dataset fetching, HTTP-Range ZIP member extraction, and LabelMe parsing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any
import urllib.request
import zipfile
import zlib

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None

from .erp_geometry import merge_labelme_shapes

HF_REPO_BASE = "https://huggingface.co/datasets/kkk2026/PanoUAV-AntiUAV-V1/resolve/main"
USER_AGENT = "annotation-quality-evaluation-v11/1.0"
_FRAME_RE = re.compile(r"frame_(\d+)\.(?:json|jpg)$")
_CD_CACHE: dict[str, dict[str, tuple[int, int, int, int]]] = {}
_CD_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()


@dataclass
class FrameAnnotation:
    """Parsed per-frame LabelMe annotation from PanoUAV-AntiUAV-V1."""

    frame_index: int
    image_path: Path
    json_path: Path
    width: int
    height: int
    is_manual: bool
    manual_anchor_frame: int | None
    manual_empty_interval: bool
    is_empty: bool
    targets: list[dict[str, Any]]
    policy: str | None = None

    @property
    def primary_target(self) -> dict[str, Any] | None:
        return self.targets[0] if self.targets else None

    @property
    def tracker_score(self) -> float | None:
        if not self.targets:
            return None
        val = self.targets[0].get("score")
        return float(val) if val is not None else None


def _get_session():
    if _requests is None:
        return None
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        _THREAD_LOCAL.session = sess
    return sess


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 60) -> bytes:
    last_exc: Exception | None = None
    sess = _get_session()
    for attempt in range(4):
        try:
            if sess is not None:
                resp = sess.get(url, headers=headers or {}, timeout=timeout)
                resp.raise_for_status()
                return resp.content
            hdrs = {"User-Agent": USER_AGENT}
            if headers:
                hdrs.update(headers)
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            time.sleep(0.4 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _http_head(url: str, timeout: int = 30) -> tuple[int, str]:
    last_exc: Exception | None = None
    sess = _get_session()
    for attempt in range(4):
        try:
            if sess is not None:
                resp = sess.head(url, allow_redirects=True, timeout=timeout)
                resp.raise_for_status()
                return int(resp.headers.get("Content-Length", "0")), resp.headers.get("Accept-Ranges", "")
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                length = int(resp.headers.get("Content-Length", "0"))
                accept_ranges = resp.headers.get("Accept-Ranges", "")
                return length, accept_ranges
        except Exception as exc:
            last_exc = exc
            time.sleep(0.4 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def fetch_manifest(cache_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download and cache PanoUAV-AntiUAV-V1 ``manifest.json``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "manifest.json"
    if force or not target.exists():
        data = _http_get(f"{HF_REPO_BASE}/manifest.json", timeout=60)
        target.write_bytes(data)
    return json.loads(target.read_text(encoding="utf-8"))


def fetch_review_segments(cache_dir: Path, force: bool = False) -> list[dict[str, str]]:
    """Download and cache ``metadata/review_segments.csv``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "review_segments.csv"
    if force or not target.exists():
        data = _http_get(f"{HF_REPO_BASE}/metadata/review_segments.csv", timeout=60)
        target.write_bytes(data)
    text = target.read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _sequence_rel_parts(archive_rel_path: str) -> tuple[str, str]:
    norm = archive_rel_path.replace("\\", "/").strip("/")
    parts = norm.split("/")
    if len(parts) != 2 or not parts[1].endswith(".zip"):
        raise ValueError(f"Expected '<camera>/<sequence>.zip', got: {archive_rel_path}")
    return parts[0], parts[1][:-4]


def download_sequence_zip(
    archive_rel_path: str,
    cache_dir: Path,
    expected_sha256: str | None = None,
    force: bool = False,
) -> Path:
    """Download one sequence ZIP, verify SHA-256 if provided, and extract it cleanly."""
    camera, sequence = _sequence_rel_parts(archive_rel_path)
    zips_dir = cache_dir / "zips" / camera
    zips_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zips_dir / f"{sequence}.zip"

    url = f"{HF_REPO_BASE}/{camera}/{sequence}.zip"
    if force or not zip_path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        hasher = hashlib.sha256()
        tmp_path = zip_path.with_suffix(".zip.part")
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                hasher.update(chunk)
        if expected_sha256 and hasher.hexdigest().lower() != expected_sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {archive_rel_path}: "
                f"got {hasher.hexdigest()}, expected {expected_sha256}"
            )
        tmp_path.replace(zip_path)
    elif expected_sha256:
        actual = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"Cached ZIP SHA-256 mismatch for {zip_path}: got {actual}, expected {expected_sha256}"
            )

    seq_dir = cache_dir / "extracted" / camera / sequence
    if force or not (seq_dir.exists() and any(seq_dir.glob("*.json"))):
        seq_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname:
                    continue
                out_file = seq_dir / fname
                with zf.open(member, "r") as src, out_file.open("wb") as dst:
                    dst.write(src.read())
    return seq_dir


def _parse_zip_central_directory(url: str, total_size: int | None = None) -> dict[str, tuple[int, int, int, int]]:
    with _CD_LOCK:
        if url in _CD_CACHE:
            return _CD_CACHE[url]
    if total_size is None:
        total_size, accept_ranges = _http_head(url)
        if total_size <= 0 or "bytes" not in accept_ranges.lower():
            raise RuntimeError(f"HTTP Range not supported for {url} (size={total_size}, Accept-Ranges={accept_ranges!r})")

    tail_len = min(65536 + 22, total_size)
    tail = _http_get(url, headers={"Range": f"bytes={total_size - tail_len}-{total_size - 1}"})
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError(f"Could not locate ZIP EOCD in {url}")

    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        raise RuntimeError(f"ZIP64 archive requires ZIP64 locator parsing for {url}")

    cd = _http_get(url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"})
    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, uncomp_sz = struct.unpack_from("<II", cd, pos + 20)
        fn_len, ex_len, cm_len = struct.unpack_from("<HHH", cd, pos + 28)
        lfh_offset = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        entries[Path(name).name] = (comp_method, comp_sz, uncomp_sz, lfh_offset)
        pos += 46 + fn_len + ex_len + cm_len
    with _CD_LOCK:
        _CD_CACHE[url] = entries
    return entries


def _download_one_range_member(
    url: str,
    archive_rel_path: str,
    fname: str,
    entry: tuple[int, int, int, int],
    seq_dir: Path,
) -> None:
    comp_method, comp_sz, _, lfh_off = entry
    span_end = lfh_off + 30 + len(fname.encode("utf-8")) + 512 + comp_sz
    blob = _http_get(url, headers={"Range": f"bytes={lfh_off}-{span_end - 1}"})
    if blob[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local file header for {fname} in {archive_rel_path}")
    fn_len, ex_len = struct.unpack_from("<HH", blob, 26)
    data_start = 30 + fn_len + ex_len
    if data_start + comp_sz > len(blob):
        blob = _http_get(
            url,
            headers={"Range": f"bytes={lfh_off + data_start}-{lfh_off + data_start + comp_sz - 1}"},
        )
        payload = blob[:comp_sz]
    else:
        payload = blob[data_start : data_start + comp_sz]

    if comp_method == 0:
        raw = payload
    elif comp_method == 8:
        raw = zlib.decompress(payload, -15)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {comp_method} for {fname}")

    (seq_dir / fname).write_bytes(raw)


def fetch_zip_members_via_range(
    archive_rel_path: str,
    frame_numbers: list[int],
    out_dir: Path,
    exts: tuple[str, ...] = (".json", ".jpg"),
) -> Path:
    """Fetch only the requested ``frame_XXXXXX`` files via concurrent HTTP Range requests."""
    camera, sequence = _sequence_rel_parts(archive_rel_path)
    seq_dir = out_dir / camera / sequence
    seq_dir.mkdir(parents=True, exist_ok=True)

    needed_names: list[str] = []
    for num in sorted(set(int(n) for n in frame_numbers if int(n) >= 1)):
        stem = f"frame_{num:06d}"
        for ext in exts:
            fname = f"{stem}{ext}"
            if not (seq_dir / fname).exists():
                needed_names.append(fname)
    if not needed_names:
        return seq_dir

    url = f"{HF_REPO_BASE}/{camera}/{sequence}.zip"
    entries = _parse_zip_central_directory(url)

    tasks = [(fname, entries[fname]) for fname in needed_names if fname in entries]
    if len(tasks) <= 1:
        for fname, ent in tasks:
            _download_one_range_member(url, archive_rel_path, fname, ent, seq_dir)
    else:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(_download_one_range_member, url, archive_rel_path, fname, ent, seq_dir)
                for fname, ent in tasks
            ]
            for fut in futs:
                fut.result()
    return seq_dir


def _extract_frame_index(path: Path) -> int:
    m = _FRAME_RE.search(path.name)
    if not m:
        raise ValueError(f"Cannot extract frame index from filename: {path.name}")
    return int(m.group(1))


def parse_frame_annotation(json_path: Path) -> FrameAnnotation:
    """Parse a single LabelMe JSON file into a ``FrameAnnotation``."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    width = int(data.get("imageWidth") or 1920)
    height = int(data.get("imageHeight") or 960)
    frame_index = _extract_frame_index(json_path)

    img_name = data.get("imagePath") or f"frame_{frame_index:06d}.jpg"
    image_path = json_path.parent / Path(img_name).name

    tracking_info = data.get("tracking_info")
    is_manual = tracking_info is None
    manual_anchor_frame: int | None = None
    manual_empty_interval = False
    policy: str | None = None
    if isinstance(tracking_info, dict):
        if tracking_info.get("manual_anchor_frame") is not None:
            manual_anchor_frame = int(tracking_info["manual_anchor_frame"])
        manual_empty_interval = bool(tracking_info.get("manual_empty_interval", False))
        policy = tracking_info.get("policy")

    shapes = data.get("shapes") or []
    targets = merge_labelme_shapes(shapes, width, height)
    if manual_anchor_frame is None and targets:
        anchor_val = targets[0].get("manual_anchor_frame")
        if anchor_val is not None:
            manual_anchor_frame = int(anchor_val)

    return FrameAnnotation(
        frame_index=frame_index,
        image_path=image_path,
        json_path=json_path,
        width=width,
        height=height,
        is_manual=is_manual,
        manual_anchor_frame=manual_anchor_frame,
        manual_empty_interval=manual_empty_interval,
        is_empty=(len(targets) == 0),
        targets=targets,
        policy=policy,
    )


def load_sequence(seq_dir: Path) -> list[FrameAnnotation]:
    """Load all ``frame_*.json`` files in ``seq_dir`` sorted by ``frame_index``."""
    json_files = sorted(seq_dir.glob("frame_*.json"))
    frames = [parse_frame_annotation(p) for p in json_files]
    frames.sort(key=lambda f: f.frame_index)
    return frames


def index_sequence(frames: list[FrameAnnotation]) -> dict[int, FrameAnnotation]:
    """Build a ``frame_index -> FrameAnnotation`` lookup dictionary."""
    return {f.frame_index: f for f in frames}


def find_anchor_frame(
    frames: list[FrameAnnotation],
    target_frame_idx: int,
    track_id: Any = None,
) -> FrameAnnotation | None:
    """Resolve the persistent manual keyframe anchor for PVR visual referencing.

    Prefers the sequence's earliest non-empty manual keyframe at or before
    ``target_frame_idx`` (matching ``track_id`` when available), falling back to
    ``manual_anchor_frame`` or the earliest non-empty manual frame in ``frames``.
    """
    by_idx = index_sequence(frames)
    target = by_idx.get(target_frame_idx)

    def _matches(frame: FrameAnnotation) -> bool:
        if frame.is_empty or not frame.image_path.exists():
            return False
        if track_id is None:
            return True
        return any(t.get("track_id") in (None, track_id) for t in frame.targets)

    # First-frame persistent visual reference: earliest manual keyframe <= target_frame_idx
    manual_before = [
        f for f in frames if f.is_manual and f.frame_index <= target_frame_idx and _matches(f)
    ]
    if manual_before:
        return manual_before[0]

    # Fallback: explicit manual_anchor_frame metadata on target frame
    if target is not None and target.manual_anchor_frame is not None:
        anc = by_idx.get(target.manual_anchor_frame)
        if anc is not None and _matches(anc):
            return anc

    # Last resort: earliest non-empty manual keyframe in the available frames
    manual_any = [f for f in frames if f.is_manual and _matches(f)]
    if manual_any:
        return manual_any[0]
    return None
