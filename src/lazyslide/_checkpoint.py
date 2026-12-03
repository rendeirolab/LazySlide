from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import socket
import tempfile
import threading
import time
import warnings
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import shapely

from lazyslide import _api
from lazyslide._utils import find_stack_level

SCHEMA_VERSION = 1
_HASH_CHUNK_SIZE = 500_000
_DEFAULT_BLOCK_SIZE = 512
_DEFAULT_MAX_DIRTY_BYTES = 512 * 1024 * 1024  # 512 MiB


class CheckpointError(RuntimeError):
    """Base error for checkpointing failures."""


class CheckpointMismatchError(CheckpointError, ValueError):
    """Raised when an existing checkpoint does not match the current run."""


class CheckpointLockError(CheckpointError):
    """Raised when another active process holds the checkpoint lock."""


class CheckpointInterrupted(BaseException):
    """Raised after flushing a checkpoint on SIGTERM/SIGUSR1.

    Inherits from ``BaseException`` (like ``KeyboardInterrupt``) so generic
    ``except Exception:`` blocks do not swallow preemption signals and batch
    schedulers (SLURM, Snakemake, Nextflow) observe a non-zero exit status.
    """

    def __init__(self, signum: int, checkpoint_dir: Path):
        self.signum = signum
        self.checkpoint_dir = checkpoint_dir
        super().__init__(
            f"Run interrupted by signal {signum}; checkpoint saved to '{checkpoint_dir}'."
        )


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` using a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync on POSIX systems."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        with suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    """Write a ``.npy`` file atomically via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a ``.npz`` archive atomically via temp file + fsync + replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".npz.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(df: Any, path: Path) -> None:
    """Write a pandas/geopandas DataFrame to Parquet atomically with fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".parquet.tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path)
        with open(tmp_path, "rb") as fh, suppress(OSError):
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def advise_dontneed(arr: np.memmap | None = None, path: Path | None = None) -> None:
    """Flush a memmap and drop its page-cache pages on Linux.

    On SLURM nodes with cgroup memory limits, dirty/clean mmap pages count
    against ``--mem``. Releasing flushed pages prevents cgroup OOM kills on
    large canvases.
    """
    if arr is not None:
        arr.flush()
    fd = None
    close_fd = False
    if arr is not None and getattr(arr, "_mmap", None) is not None:
        # Try to open by filename if available so we can fsync + fadvise.
        filename = getattr(arr, "filename", None)
        if filename is not None:
            path = Path(filename)
    if path is not None and path.exists():
        try:
            fd = os.open(path, os.O_RDONLY)
            close_fd = True
        except OSError:
            fd = None
    if fd is not None:
        try:
            with suppress(OSError):
                os.fsync(fd)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                with suppress(OSError):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            if close_fd:
                os.close(fd)


def _hash_geometries(geoms) -> str:
    """Stream geometry bounding boxes into a BLAKE2b hash with bounded RAM."""
    hasher = hashlib.blake2b(digest_size=16)
    n = len(geoms)
    arr = np.asarray(geoms)
    for start in range(0, n, _HASH_CHUNK_SIZE):
        chunk = arr[start : start + _HASH_CHUNK_SIZE]
        bounds = np.ascontiguousarray(shapely.bounds(chunk), dtype="<f8")
        hasher.update(bounds.tobytes())
    return hasher.hexdigest()


def fingerprint_tiles(wsi, tile_key: str) -> dict[str, Any]:
    """Build a compact, mount-independent fingerprint of a WSI tile table."""
    tiles = wsi.shapes[tile_key]
    spec = wsi.tile_spec(tile_key)
    spec_dict = None
    if spec is not None:
        spec_dict = {
            "width": int(spec.width),
            "height": int(spec.height),
            "base_width": int(spec.base_width),
            "base_height": int(spec.base_height),
            "base_stride_width": int(spec.base_stride_width),
            "base_stride_height": int(spec.base_stride_height),
            "base_downsample": float(spec.base_downsample),
            "mpp": None if spec.mpp is None else float(spec.mpp),
            "tissue_name": spec.tissue_name,
        }
    props = wsi.properties
    return {
        "slide_shape": [int(x) for x in props.shape[:2]],
        "slide_mpp": None if props.mpp is None else float(props.mpp),
        "tile_key": tile_key,
        "n_tiles": len(tiles),
        "tile_bounds_hash": _hash_geometries(tiles.geometry),
        "tile_spec": spec_dict,
    }


def fingerprint_shapes(gdf) -> dict[str, Any]:
    """Build a compact fingerprint of a GeoDataFrame's geometries."""
    return {
        "n_shapes": len(gdf),
        "bounds_hash": _hash_geometries(gdf.geometry),
    }


def fingerprint_model(
    model: Any,
    *,
    model_name: str | None = None,
    model_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build a JSON-serializable model fingerprint plus any unverified warnings."""
    unverified: list[str] = []
    if isinstance(model, str):
        fp: dict[str, Any] = {"kind": "registry", "name": model}
    elif model_path is not None:
        fp = {"kind": "file"}
    else:
        cls = type(model)
        fp = {
            "kind": "object",
            "class": f"{cls.__module__}.{cls.__qualname__}",
            "name": model_name or getattr(model, "name", None),
        }
        if not hasattr(model, "name"):
            unverified.append(
                f"Custom model {fp['class']!r} cannot be verified for weight/code changes on resume."
            )
    if model_path is not None:
        p = Path(model_path)
        st = p.stat()
        fp["model_path"] = {
            "name": p.name,
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
    if extra:
        fp["extra"] = _json_safe(extra)
    return fp, unverified


def fingerprint_amp(amp: bool | None, autocast_dtype: Any) -> dict[str, Any]:
    """Soft fingerprint for AMP settings (changes warn instead of failing)."""
    resolved_amp = bool(_api.default_value("amp", amp))
    dtype_str = None
    if resolved_amp:
        dt = _api.default_value("autocast_dtype", autocast_dtype)
        dtype_str = str(dt)
    return {"amp": resolved_amp, "autocast_dtype": dtype_str}


def _json_safe(obj: Any) -> Any:
    """Convert common Python/NumPy/Path objects into JSON-serializable values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {
            str(k): _json_safe(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def resumable_subset(dataset, start_idx: int):
    """Return a picklable Subset starting at ``start_idx`` (zero I/O for skipped tiles)."""
    if start_idx <= 0:
        return dataset
    from torch.utils.data import Subset

    return Subset(dataset, range(start_idx, len(dataset)))


def validate_checkpoint_loader_kwargs(kwargs: dict[str, Any]) -> None:
    """Reject DataLoader kwargs that break deterministic resume."""
    if kwargs.get("shuffle"):
        raise ValueError("Cannot use shuffle=True with checkpointing enabled.")
    for forbidden in ("sampler", "batch_sampler"):
        if kwargs.get(forbidden) is not None:
            raise ValueError(
                f"Cannot use {forbidden!r} with checkpointing enabled; "
                "deterministic sequential indexing is required for resume."
            )
    if kwargs.get("drop_last"):
        raise ValueError("Cannot use drop_last=True with checkpointing enabled.")


def _clear_checkpoint_artifacts(checkpoint_dir: Path) -> None:
    """Remove only known LazySlide checkpoint files/subdirs, leaving other files untouched."""
    if not checkpoint_dir.exists():
        return
    for name in ("manifest.json", "blocks", "chunks", "tissues"):
        target = checkpoint_dir / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            with suppress(OSError):
                target.unlink()
    for pattern in ("*.npy", "*.parquet", "*.tmp"):
        for p in checkpoint_dir.glob(pattern):
            with suppress(OSError):
                p.unlink()


class CheckpointManager:
    """Manages checkpoint lifecycle, locking, manifest validation, and signal safety."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        task: str,
        fingerprint: dict[str, Any],
        soft_fingerprint: dict[str, Any] | None = None,
        unverified_warnings: list[str] | None = None,
        mode: Literal["resume", "overwrite"] = "resume",
        interval: float | None = None,
    ):
        if isinstance(checkpoint_dir, bool):
            raise TypeError(
                "`checkpoint` must be a directory path (str or Path) or None, not a bool."
            )
        if mode not in ("resume", "overwrite"):
            raise ValueError(
                f"`checkpoint_mode` must be 'resume' or 'overwrite', got {mode!r}."
            )
        self.dir = Path(checkpoint_dir)
        self.manifest_path = self.dir / "manifest.json"
        self.lock_path = self.dir / ".lock"
        self.task = task
        self.fingerprint = _json_safe(fingerprint)
        self.soft_fingerprint = _json_safe(soft_fingerprint or {})
        self._unverified_warnings = list(unverified_warnings or [])
        self.mode = mode
        resolved_interval = _api.default_value("checkpoint_interval", interval)
        if isinstance(resolved_interval, bool) or not isinstance(
            resolved_interval, (int, float)
        ):
            raise TypeError("checkpoint_interval must be a non-negative number.")
        if resolved_interval < 0 or math.isnan(resolved_interval):
            raise ValueError("checkpoint_interval must be non-negative.")
        self.interval = float(resolved_interval)

        self.resumed = False
        self.state: dict[str, Any] = {}
        self.interrupted_signal: int | None = None
        self._lock_acquired = False
        self._last_flush = time.monotonic()

    def __enter__(self) -> Self:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._acquire_lock()
        try:
            self._init_state()
        except BaseException:
            self._release_lock()
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._release_lock()

    def _acquire_lock(self) -> None:
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started_at": time.time(),
            }
        )
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            info = ""
            with suppress(OSError):
                info = f" ({self.lock_path.read_text(encoding='utf-8').strip()})"
            raise CheckpointLockError(
                f"Checkpoint directory '{self.dir}' is locked by another active run{info}. "
                f"If no other process is running, remove '{self.lock_path}' and retry."
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            with suppress(OSError):
                self.lock_path.unlink(missing_ok=True)
            raise
        self._lock_acquired = True

    def _release_lock(self) -> None:
        if self._lock_acquired:
            with suppress(OSError):
                self.lock_path.unlink(missing_ok=True)
            self._lock_acquired = False

    def _init_state(self) -> None:
        if self.mode == "overwrite":
            _clear_checkpoint_artifacts(self.dir)
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as fh:
                manifest = json.load(fh)
            self._validate_manifest(manifest)
            self.state = manifest.get("state", {})
            self.resumed = True
            for msg in self._unverified_warnings:
                warnings.warn(msg, stacklevel=find_stack_level())
        else:
            self.state = {
                "status": "in_progress",
                "next_tile_idx": 0,
                "meta": {},
            }
            self.resumed = False
            self._write_manifest()
        self._last_flush = time.monotonic()

    def _validate_manifest(self, manifest: dict[str, Any]) -> None:
        version = manifest.get("version")
        if version != SCHEMA_VERSION:
            raise CheckpointMismatchError(
                f"Checkpoint at '{self.dir}' has schema version {version!r}, "
                f"expected {SCHEMA_VERSION}. Pass checkpoint_mode='overwrite' to start fresh."
            )
        task = manifest.get("task")
        if task != self.task:
            raise CheckpointMismatchError(
                f"Checkpoint at '{self.dir}' was created for task {task!r}, "
                f"not {self.task!r}. Use a different checkpoint directory or "
                f"checkpoint_mode='overwrite'."
            )
        saved_fp = manifest.get("fingerprint", {})
        diffs = []
        for key in sorted(set(saved_fp) | set(self.fingerprint)):
            if saved_fp.get(key) != self.fingerprint.get(key):
                diffs.append(
                    f"  - {key}: checkpoint={saved_fp.get(key)!r} != current={self.fingerprint.get(key)!r}"
                )
        if diffs:
            details = "\n".join(diffs)
            raise CheckpointMismatchError(
                f"Checkpoint at '{self.dir}' does not match the current run:\n"
                f"{details}\n"
                "Use a different checkpoint directory or pass checkpoint_mode='overwrite' to restart."
            )
        saved_soft = manifest.get("soft_fingerprint", {})
        soft_diffs = [
            f"{k}: {saved_soft.get(k)!r} -> {self.soft_fingerprint.get(k)!r}"
            for k in sorted(set(saved_soft) | set(self.soft_fingerprint))
            if saved_soft.get(k) != self.soft_fingerprint.get(k)
        ]
        if soft_diffs:
            warnings.warn(
                f"Resuming checkpoint '{self.dir}' with changed numerical settings "
                f"({', '.join(soft_diffs)}); minor numerical differences may occur.",
                stacklevel=find_stack_level(),
            )

    def _write_manifest(self) -> None:
        now = time.time()
        payload = {
            "version": SCHEMA_VERSION,
            "task": self.task,
            "fingerprint": self.fingerprint,
            "soft_fingerprint": self.soft_fingerprint,
            "state": self.state,
            "updated_at": now,
        }
        _atomic_write_json(self.manifest_path, payload)

    @property
    def is_completed(self) -> bool:
        return self.state.get("status") == "completed"

    @property
    def next_tile_idx(self) -> int:
        return int(self.state.get("next_tile_idx", 0))

    @property
    def meta(self) -> dict[str, Any]:
        return self.state.setdefault("meta", {})

    def should_flush(self) -> bool:
        if self.interval == 0:
            return True
        return (time.monotonic() - self._last_flush) >= self.interval

    def commit(self, updates: dict[str, Any] | None = None) -> None:
        if updates:
            self.state.update(updates)
        self._write_manifest()
        self._last_flush = time.monotonic()

    def mark_completed(self, updates: dict[str, Any] | None = None) -> None:
        merged = {"status": "completed"}
        if updates:
            merged.update(updates)
        self.commit(merged)

    @contextmanager
    def guard_signals(self):
        """Install temporary SIGTERM / SIGUSR1 handlers on the main thread/process."""
        self.interrupted_signal = None
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        main_pid = os.getpid()
        sigs = [signal.SIGTERM]
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is not None:
            sigs.append(sigusr1)

        prev_handlers = {}

        def _handler(signum, _frame):
            if os.getpid() == main_pid:
                self.interrupted_signal = signum

        for sig in sigs:
            with suppress(ValueError, OSError):
                prev_handlers[sig] = signal.signal(sig, _handler)
        try:
            yield
        finally:
            for sig, prev in prev_handlers.items():
                with suppress(ValueError, OSError):
                    signal.signal(sig, prev)

    def raise_if_interrupted(self) -> None:
        if self.interrupted_signal is not None:
            raise CheckpointInterrupted(self.interrupted_signal, self.dir)


class COWBlockAccumulator:
    """Copy-on-write spatial block accumulator for crash-safe dense blending.

    Accumulates weighted tile predictions and weights into fixed-size spatial
    blocks ``(block_size, block_size)``. Dirty blocks are kept in a bounded
    in-memory cache and flushed to immutable versioned ``.npy`` files on
    checkpoint commit; old block versions are unlinked only after
    ``manifest.json`` is atomically updated.

    Supports both ``channels_last=True`` (``(H, W, C)``, for ``virtual_stain``)
    and ``channels_last=False`` (``(C, H, W)``, for ``SemanticSegmentationRunner``).
    """

    def __init__(
        self,
        blocks_dir: Path,
        shape_hw: tuple[int, int],
        n_channels: int,
        *,
        channels_last: bool = True,
        block_size: int = _DEFAULT_BLOCK_SIZE,
        max_dirty_bytes: int = _DEFAULT_MAX_DIRTY_BYTES,
        active_blocks: dict[str, int] | None = None,
    ):
        self.blocks_dir = Path(blocks_dir)
        self.height, self.width = int(shape_hw[0]), int(shape_hw[1])
        self.n_channels = int(n_channels)
        self.channels_last = channels_last
        self.block_size = int(block_size)
        self.max_dirty_bytes = int(max_dirty_bytes)
        # Mapping "by_bx" -> committed version seq
        self.active_blocks: dict[str, int] = dict(active_blocks or {})
        self._dirty: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._dirty_bytes = 0

    def _block_key(self, by: int, bx: int) -> str:
        return f"{by}_{bx}"

    def _block_bounds(self, by: int, bx: int) -> tuple[int, int, int, int]:
        y0 = by * self.block_size
        x0 = bx * self.block_size
        y1 = min(y0 + self.block_size, self.height)
        x1 = min(x0 + self.block_size, self.width)
        return y0, y1, x0, x1

    def _block_paths(self, by: int, bx: int, seq: int) -> tuple[Path, Path]:
        stem = f"{by}_{bx}_v{seq}"
        return self.blocks_dir / f"{stem}_val.npy", self.blocks_dir / f"{stem}_w.npy"

    def _load_or_create_block(self, by: int, bx: int) -> tuple[np.ndarray, np.ndarray]:
        coord = (by, bx)
        if coord in self._dirty:
            return self._dirty[coord]
        key = self._block_key(by, bx)
        if key in self.active_blocks:
            val_path, w_path = self._block_paths(by, bx, self.active_blocks[key])
            val = np.load(val_path)
            w = np.load(w_path)
        else:
            y0, y1, x0, x1 = self._block_bounds(by, bx)
            bh, bw = y1 - y0, x1 - x0
            val_shape = (
                (bh, bw, self.n_channels)
                if self.channels_last
                else (self.n_channels, bh, bw)
            )
            val = np.zeros(val_shape, dtype=np.float32)
            w = np.zeros((bh, bw), dtype=np.float32)
        self._dirty[coord] = (val, w)
        self._dirty_bytes += val.nbytes + w.nbytes
        return val, w

    def add_tile(
        self,
        y: int,
        x: int,
        weighted_tile: np.ndarray,
        weight: np.ndarray,
    ) -> None:
        """Accumulate a pre-weighted tile and its weight map at ``(y, x)``.

        ``weighted_tile`` has shape ``(th, tw, C)`` when ``channels_last=True``
        or ``(C, th, tw)`` when ``channels_last=False``. ``weight`` has shape
        ``(th, tw)``.
        """
        th, tw = weight.shape
        y_start = max(0, y)
        x_start = max(0, x)
        y_end = min(y + th, self.height)
        x_end = min(x + tw, self.width)
        if y_end <= y_start or x_end <= x_start:
            return

        by_start = y_start // self.block_size
        by_end = (y_end - 1) // self.block_size + 1
        bx_start = x_start // self.block_size
        bx_end = (x_end - 1) // self.block_size + 1

        for by in range(by_start, by_end):
            by0, by1, _, _ = self._block_bounds(by, 0)
            iy0 = max(y_start, by0)
            iy1 = min(y_end, by1)
            for bx in range(bx_start, bx_end):
                _, _, bx0, bx1 = self._block_bounds(by, bx)
                ix0 = max(x_start, bx0)
                ix1 = min(x_end, bx1)

                val, w = self._load_or_create_block(by, bx)
                ty0, ty1 = iy0 - y, iy1 - y
                tx0, tx1 = ix0 - x, ix1 - x
                ly0, ly1 = iy0 - by0, iy1 - by0
                lx0, lx1 = ix0 - bx0, ix1 - bx0

                if self.channels_last:
                    val[ly0:ly1, lx0:lx1] += weighted_tile[ty0:ty1, tx0:tx1]
                else:
                    val[:, ly0:ly1, lx0:lx1] += weighted_tile[:, ty0:ty1, tx0:tx1]
                w[ly0:ly1, lx0:lx1] += weight[ty0:ty1, tx0:tx1]

    def needs_memory_flush(self) -> bool:
        return self._dirty_bytes >= self.max_dirty_bytes

    def has_dirty(self) -> bool:
        return bool(self._dirty)

    def flush_dirty(self, next_seq: int) -> tuple[dict[str, int], list[Path]]:
        """Write dirty blocks as version ``next_seq``.

        Returns ``(new_active_blocks, superseded_paths)``. Call
        ``cleanup_files(superseded_paths)`` and ``clear_dirty()`` only AFTER
        ``manifest.json`` is atomically committed.
        """
        new_active = dict(self.active_blocks)
        superseded: list[Path] = []
        if not self._dirty:
            return new_active, superseded

        self.blocks_dir.mkdir(parents=True, exist_ok=True)
        for (by, bx), (val, w) in self._dirty.items():
            key = self._block_key(by, bx)
            if key in self.active_blocks:
                old_val, old_w = self._block_paths(by, bx, self.active_blocks[key])
                superseded.extend([old_val, old_w])
            val_path, w_path = self._block_paths(by, bx, next_seq)
            _atomic_save_npy(val_path, val)
            _atomic_save_npy(w_path, w)
            new_active[key] = next_seq
        _fsync_dir(self.blocks_dir)
        return new_active, superseded

    def commit_dirty(self, new_active: dict[str, int], superseded: list[Path]) -> None:
        """Finalize in-memory state and delete superseded block versions."""
        self.active_blocks = dict(new_active)
        self._dirty.clear()
        self._dirty_bytes = 0
        for p in superseded:
            with suppress(OSError):
                p.unlink(missing_ok=True)

    def finalize_to_memmap(self, out_path: Path) -> np.memmap:
        """Normalize all committed blocks into a finalized ``.npy`` memmap.

        Writes to a temporary file and atomically replaces ``out_path`` so a
        crash mid-finalization leaves the raw blocks intact.
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.stem}.finalizing.npy")
        shape = (
            (self.height, self.width, self.n_channels)
            if self.channels_last
            else (self.n_channels, self.height, self.width)
        )
        out = np.lib.format.open_memmap(
            tmp_path,
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
        try:
            # Ensure zero-initialized (open_memmap allocates sparse zeros on POSIX,
            # explicit zeroing per-block only where written is unnecessary; unwritten
            # regions are already 0).
            written_bytes = 0
            for key, seq in self.active_blocks.items():
                by_s, bx_s = key.split("_")
                by, bx = int(by_s), int(bx_s)
                y0, y1, x0, x1 = self._block_bounds(by, bx)
                val_path, w_path = self._block_paths(by, bx, seq)
                val = np.load(val_path)
                w = np.load(w_path)
                covered = w > 0
                if covered.any():
                    if self.channels_last:
                        val[covered] /= w[covered, np.newaxis]
                        out[y0:y1, x0:x1] = val
                    else:
                        np.divide(
                            val,
                            w[np.newaxis, :, :],
                            out=val,
                            where=covered[np.newaxis, :, :],
                        )
                        out[:, y0:y1, x0:x1] = val
                    written_bytes += val.nbytes
                    if written_bytes >= self.max_dirty_bytes:
                        advise_dontneed(out, tmp_path)
                        written_bytes = 0
            advise_dontneed(out, tmp_path)
            out = None
            os.replace(tmp_path, out_path)
            _fsync_dir(out_path.parent)
        except BaseException:
            out = None
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        return np.load(out_path, mmap_mode="r")

    def iter_normalized_blocks(self):
        """Yield ``(normalized_val, (y0, y1, x0, x1))`` for each non-empty block."""
        sorted_items = sorted(
            self.active_blocks.items(),
            key=lambda kv: tuple(int(part) for part in kv[0].split("_")),
        )
        for key, seq in sorted_items:
            by_s, bx_s = key.split("_")
            by, bx = int(by_s), int(bx_s)
            y0, y1, x0, x1 = self._block_bounds(by, bx)
            val_path, w_path = self._block_paths(by, bx, seq)
            val = np.load(val_path)
            w = np.load(w_path)
            covered = w > 0
            if not covered.any():
                continue
            if self.channels_last:
                val[covered] /= w[covered, np.newaxis]
            else:
                np.divide(
                    val, w[np.newaxis, :, :], out=val, where=covered[np.newaxis, :, :]
                )
            yield val, (y0, y1, x0, x1)
