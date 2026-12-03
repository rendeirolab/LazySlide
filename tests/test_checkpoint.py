"""Tests for resumable checkpointing across tile-inference functions and
tile-extent output canvas in ``virtual_stain``."""

from __future__ import annotations

import json
import signal
from pathlib import Path

import numpy as np
import pytest
import torch
from lazyslide_models.base import SegmentationOutput
from spatialdata.transformations import Scale, Sequence, Translation, get_transformation

import lazyslide as zs
from lazyslide._checkpoint import (
    CheckpointInterrupted,
    CheckpointLockError,
    CheckpointManager,
    CheckpointMismatchError,
    COWBlockAccumulator,
)
from lazyslide.preprocess._tiles import _add_tiles
from lazyslide.tools import virtual_stain

from .mock_models import (
    MockCellTypeSegmentationModel,
    MockMarkerMapModel,
    MockRosieModel,
    MockSemanticSegmentationModel,
    MockTileModel,
    MockVirtualStainModel,
)


def _interrupt_model(
    model, method_name: str, fail_after: int, *, mode: str = "keyboard"
):
    """Patch ``method_name`` on ``model`` in-place (preserving its class/protocol)
    so it raises KeyboardInterrupt or sends SIGTERM on the ``fail_after``-th call."""
    orig = getattr(model, method_name)
    counter = {"calls": 0}

    def wrapped(*args, **kwargs):
        out = orig(*args, **kwargs)
        counter["calls"] += 1
        if counter["calls"] == fail_after:
            if mode == "keyboard":
                raise KeyboardInterrupt("simulated interrupt")
            if mode == "sigterm":
                signal.raise_signal(signal.SIGTERM)
        return out

    setattr(model, method_name, wrapped)
    return model, counter


# ── Settings & Core CheckpointManager ─────────────────────────────────────────


def test_settings_checkpoint_interval():
    orig = zs.settings.checkpoint_interval
    try:
        assert orig == 300.0
        zs.settings.checkpoint_interval = 0
        assert zs.settings.checkpoint_interval == 0.0
        zs.settings.checkpoint_interval = 60.5
        assert zs.settings.checkpoint_interval == 60.5
        with pytest.raises(TypeError):
            zs.settings.checkpoint_interval = True
        with pytest.raises(ValueError):
            zs.settings.checkpoint_interval = -1
        with pytest.raises(ValueError):
            zs.settings.checkpoint_interval = float("nan")
    finally:
        zs.settings.checkpoint_interval = orig


def test_checkpoint_manager_lock_mismatch_and_safe_overwrite(tmp_path: Path):
    ckpt_dir = tmp_path / "run"
    unrelated = ckpt_dir / "keep_me.txt"
    ckpt_dir.mkdir()
    unrelated.write_text("user file", encoding="utf-8")

    fp1 = {"model": "a", "n_tiles": 10}
    fp2 = {"model": "b", "n_tiles": 10}

    with CheckpointManager(ckpt_dir, task="test", fingerprint=fp1, interval=0) as cm:
        assert not cm.resumed
        # Concurrent lock must fail fast
        with (
            pytest.raises(CheckpointLockError),
            CheckpointManager(ckpt_dir, task="test", fingerprint=fp1),
        ):
            pass
        cm.commit({"next_tile_idx": 5})

    # Resume with matching fingerprint succeeds
    with CheckpointManager(ckpt_dir, task="test", fingerprint=fp1) as cm:
        assert cm.resumed
        assert cm.next_tile_idx == 5

    # Mismatched fingerprint fails with actionable error
    with (
        pytest.raises(CheckpointMismatchError, match="model"),
        CheckpointManager(ckpt_dir, task="test", fingerprint=fp2),
    ):
        pass

    # Mismatched task fails
    with (
        pytest.raises(CheckpointMismatchError, match="task"),
        CheckpointManager(ckpt_dir, task="other_task", fingerprint=fp1),
    ):
        pass

    # Overwrite clears checkpoint artifacts but keeps unrelated user files
    with CheckpointManager(
        ckpt_dir, task="test", fingerprint=fp2, mode="overwrite"
    ) as cm:
        assert not cm.resumed
        assert cm.next_tile_idx == 0
    assert unrelated.exists()

    # Bool checkpoint path is rejected
    with pytest.raises(TypeError, match="directory path"):
        CheckpointManager(True, task="test", fingerprint=fp1)  # type: ignore[arg-type]


def test_checkpoint_manager_soft_fingerprint_warns(tmp_path: Path):
    ckpt_dir = tmp_path / "soft"
    fp = {"model": "a"}
    with CheckpointManager(
        ckpt_dir, task="test", fingerprint=fp, soft_fingerprint={"amp": False}
    ):
        pass
    with (
        pytest.warns(UserWarning, match="amp"),
        CheckpointManager(
            ckpt_dir, task="test", fingerprint=fp, soft_fingerprint={"amp": True}
        ),
    ):
        pass


@pytest.mark.parametrize("channels_last", [True, False])
def test_cow_block_accumulator_resume_matches_fresh(
    tmp_path: Path, channels_last: bool
):
    rng = np.random.default_rng(42)
    H, W, C = 40, 50, 3
    tiles = [
        (0, 0, rng.random((16, 16, C)).astype(np.float32)),
        (8, 10, rng.random((16, 16, C)).astype(np.float32)),
        (16, 20, rng.random((16, 16, C)).astype(np.float32)),
        (24, 30, rng.random((16, 16, C)).astype(np.float32)),
    ]
    weight = np.ones((16, 16), dtype=np.float32) * 0.5

    # Reference direct blend
    ref_val = np.zeros((H, W, C), dtype=np.float32)
    ref_w = np.zeros((H, W), dtype=np.float32)
    for y, x, t in tiles:
        y2, x2 = min(y + 16, H), min(x + 16, W)
        ref_val[y:y2, x:x2] += t[: y2 - y, : x2 - x] * weight[: y2 - y, : x2 - x, None]
        ref_w[y:y2, x:x2] += weight[: y2 - y, : x2 - x]
    cov = ref_w > 0
    ref_val[cov] /= ref_w[cov, None]
    expected = ref_val if channels_last else ref_val.transpose(2, 0, 1)

    # First half -> commit -> resume -> second half -> finalize
    blocks_dir = tmp_path / "blocks"
    acc1 = COWBlockAccumulator(
        blocks_dir, (H, W), C, channels_last=channels_last, block_size=16
    )
    for y, x, t in tiles[:2]:
        wt = t * weight[..., None]
        acc1.add_tile(y, x, wt if channels_last else wt.transpose(2, 0, 1), weight)
    active, superseded = acc1.flush_dirty(1)
    acc1.commit_dirty(active, superseded)

    acc2 = COWBlockAccumulator(
        blocks_dir,
        (H, W),
        C,
        channels_last=channels_last,
        block_size=16,
        active_blocks=active,
    )
    for y, x, t in tiles[2:]:
        wt = t * weight[..., None]
        acc2.add_tile(y, x, wt if channels_last else wt.transpose(2, 0, 1), weight)
    active2, superseded2 = acc2.flush_dirty(2)
    acc2.commit_dirty(active2, superseded2)

    out = acc2.finalize_to_memmap(tmp_path / "final.npy")
    np.testing.assert_allclose(np.asarray(out), expected, atol=1e-6)
    # Superseded v1 files should have been removed
    for p in superseded2:
        assert not p.exists()


# ── virtual_stain: canvas="tiles" + checkpoint resume ─────────────────────────


def test_virtual_stain_canvas_tiles_per_tile_alignment(wsi_small):
    """canvas='tiles' allocates a smaller canvas with Scale+Translation that
    maps every pixel to the exact same global coordinates as canvas='slide'."""
    full_tiles = wsi_small.shapes["tiles"]
    # Pick a non-zero-origin subset of tiles
    sub_tiles = full_tiles.iloc[len(full_tiles) // 2 :].reset_index(drop=True)
    sub_key = "tiles_sub_ckpt"
    _add_tiles(wsi_small, sub_tiles, wsi_small.tile_spec("tiles"), key_added=sub_key)

    try:
        model = MockTileModel()
        virtual_stain(
            wsi_small,
            model=model,
            tile_key=sub_key,
            image_key="sub_slide",
            canvas="slide",
            batch_size=8,
            pbar=False,
        )
        virtual_stain(
            wsi_small,
            model=model,
            tile_key=sub_key,
            image_key="sub_tiles",
            canvas="tiles",
            batch_size=8,
            pbar=False,
        )

        img_slide = wsi_small.images["sub_slide"]
        img_tiles = wsi_small.images["sub_tiles"]
        assert img_tiles.shape[1] <= img_slide.shape[1]
        assert img_tiles.shape[2] <= img_slide.shape[2]
        assert img_tiles.size < img_slide.size

        tf = img_tiles.attrs["transform"]["global"]
        assert isinstance(tf, Sequence)
        scale_tf, trans_tf = tf.transformations
        assert isinstance(scale_tf, Scale)
        assert isinstance(trans_tf, Translation)

        sy, sx = scale_tf.scale
        ty, tx = trans_tf.translation
        r_off = round(ty / sy)
        c_off = round(tx / sx)

        arr_slide = np.asarray(img_slide)
        arr_tiles = np.asarray(img_tiles)
        h, w = arr_tiles.shape[1], arr_tiles.shape[2]
        np.testing.assert_array_equal(
            arr_tiles, arr_slide[:, r_off : r_off + h, c_off : c_off + w]
        )
    finally:
        for k in ("sub_slide", "sub_tiles"):
            if k in wsi_small.images:
                del wsi_small.images[k]
        if sub_key in wsi_small.shapes:
            del wsi_small.shapes[sub_key]


def test_virtual_stain_canvas_tiles_dense_alignment(wsi_small):
    full_tiles = wsi_small.shapes["tiles"]
    sub_tiles = full_tiles.iloc[len(full_tiles) // 2 :].reset_index(drop=True)
    sub_key = "tiles_sub_dense"
    _add_tiles(wsi_small, sub_tiles, wsi_small.tile_spec("tiles"), key_added=sub_key)

    try:
        model = MockMarkerMapModel()
        virtual_stain(
            wsi_small,
            model=model,
            tile_key=sub_key,
            image_key="dense_slide",
            canvas="slide",
            batch_size=4,
            pbar=False,
        )
        virtual_stain(
            wsi_small,
            model=model,
            tile_key=sub_key,
            image_key="dense_tiles",
            canvas="tiles",
            batch_size=4,
            pbar=False,
        )

        img_slide = wsi_small.images["dense_slide"]
        img_tiles = wsi_small.images["dense_tiles"]
        assert img_tiles.size < img_slide.size

        tf = img_tiles.attrs["transform"]["global"]
        assert isinstance(tf, Sequence)
        scale_tf, trans_tf = tf.transformations
        sy, sx = scale_tf.scale
        ty, tx = trans_tf.translation
        y_off = round(ty / sy)
        x_off = round(tx / sx)

        arr_slide = np.asarray(img_slide)
        arr_tiles = np.asarray(img_tiles)
        h, w = arr_tiles.shape[1], arr_tiles.shape[2]
        np.testing.assert_allclose(
            arr_tiles, arr_slide[:, y_off : y_off + h, x_off : x_off + w], atol=1e-6
        )
    finally:
        for k in ("dense_slide", "dense_tiles"):
            if k in wsi_small.images:
                del wsi_small.images[k]
        if sub_key in wsi_small.shapes:
            del wsi_small.shapes[sub_key]


class _DeterministicRosieModel(MockRosieModel):
    """Image-dependent ROSIE mock whose output is invariant to batch_size."""

    @torch.inference_mode()
    def predict(self, image):
        # Per-sample deterministic value in [1, 11) derived from input pixels
        means = image.float().mean(dim=(-3, -2, -1)).cpu().numpy()
        offsets = np.linspace(1.0, 5.0, len(self.columns), dtype=np.float32)
        values = (means[:, None] * 6.0 + offsets[None, :]).astype(np.float32)
        return dict(zip(self.columns, values.T, strict=True))


class _DeterministicCellTypeModel(MockCellTypeSegmentationModel):
    """Image-dependent cell segmentation mock whose patch tokens are batch-size-invariant."""

    def segment(self, image):
        out = super().segment(image)
        _B, _C, H, W = image.shape
        PH, PW = H // 16, W // 16
        means = image.float().mean(dim=(-3, -2, -1)).cpu().numpy()  # (B,)
        dims = np.arange(self._EMBED_DIM, dtype=np.float32)[None, :, None, None]
        tokens = (means[:, None, None, None] + dims * 0.01) * np.ones(
            (1, 1, PH, PW), dtype=np.float32
        )
        return SegmentationOutput(
            instance_map=out.instance_map,
            probability_map=out.probability_map,
            patch_token_map=tokens.astype(np.float32),
            classes=out.classes,
        )


@pytest.mark.parametrize("postprocess", [False, True])
def test_virtual_stain_per_tile_interrupt_and_resume(
    wsi_small, tmp_path: Path, postprocess: bool
):
    ckpt_dir = tmp_path / f"rosie_pp_{postprocess}"
    try:
        virtual_stain(
            wsi_small,
            model=_DeterministicRosieModel(),
            image_key="ref_rosie",
            postprocess=postprocess,
            batch_size=8,
            pbar=False,
        )
        expected = np.array(wsi_small.images["ref_rosie"])

        # Run 1: interrupt after 2 batches (with batch_size=4)
        interrupter, _ = _interrupt_model(
            _DeterministicRosieModel(), "predict", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            virtual_stain(
                wsi_small,
                model=interrupter,
                image_key="res_rosie",
                postprocess=postprocess,
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        # Run 2: resume with a DIFFERENT batch_size (10)
        virtual_stain(
            wsi_small,
            model=_DeterministicRosieModel(),
            image_key="res_rosie",
            postprocess=postprocess,
            batch_size=10,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        np.testing.assert_array_equal(
            np.asarray(wsi_small.images["res_rosie"]), expected
        )

        # Run 3: re-running a completed checkpoint skips inference
        spy, spy_counter = _interrupt_model(
            _DeterministicRosieModel(), "predict", fail_after=1
        )
        virtual_stain(
            wsi_small,
            model=spy,
            image_key="res_rosie_reload",
            postprocess=postprocess,
            batch_size=8,
            pbar=False,
            checkpoint=ckpt_dir,
        )
        assert spy_counter["calls"] == 0
        np.testing.assert_array_equal(
            np.asarray(wsi_small.images["res_rosie_reload"]), expected
        )
    finally:
        for k in ("ref_rosie", "res_rosie", "res_rosie_reload"):
            if k in wsi_small.images:
                del wsi_small.images[k]


def test_virtual_stain_dense_sigterm_and_resume(wsi_small, tmp_path: Path):
    ckpt_dir = tmp_path / "dense_sigterm"
    try:
        virtual_stain(
            wsi_small,
            model=MockMarkerMapModel(),
            image_key="ref_dense",
            canvas="tiles",
            batch_size=8,
            pbar=False,
        )
        expected = np.array(wsi_small.images["ref_dense"])

        # Simulate SLURM SIGTERM after batch 2
        interrupter, _ = _interrupt_model(
            MockMarkerMapModel(), "predict", fail_after=2, mode="sigterm"
        )
        with pytest.raises(CheckpointInterrupted) as exc_info:
            virtual_stain(
                wsi_small,
                model=interrupter,
                image_key="res_dense",
                canvas="tiles",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )
        assert exc_info.value.signum == signal.SIGTERM

        # Resume with different batch_size
        virtual_stain(
            wsi_small,
            model=MockMarkerMapModel(),
            image_key="res_dense",
            canvas="tiles",
            batch_size=7,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        np.testing.assert_allclose(
            np.asarray(wsi_small.images["res_dense"]), expected, atol=1e-6
        )

        # Mismatched canvas raises CheckpointMismatchError
        with pytest.raises(CheckpointMismatchError, match="canvas"):
            virtual_stain(
                wsi_small,
                model=MockMarkerMapModel(),
                image_key="res_dense",
                canvas="slide",
                batch_size=8,
                pbar=False,
                checkpoint=ckpt_dir,
            )
    finally:
        for k in ("ref_dense", "res_dense"):
            if k in wsi_small.images:
                del wsi_small.images[k]


def test_virtual_stain_rgb_stain_checkpoint_resume(wsi_small, tmp_path: Path):
    ckpt_dir = tmp_path / "rgb_stain"
    model = MockVirtualStainModel()
    try:
        virtual_stain(
            wsi_small,
            model=model,
            image_key="ref_vs",
            canvas="tiles",
            batch_size=8,
            pbar=False,
        )
        interrupter, _ = _interrupt_model(
            MockVirtualStainModel(), "predict", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            virtual_stain(
                wsi_small,
                model=interrupter,
                image_key="res_vs",
                canvas="tiles",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )
        virtual_stain(
            wsi_small,
            model=MockVirtualStainModel(),
            image_key="res_vs",
            canvas="tiles",
            batch_size=6,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        for stain in model.stains:
            safe = stain.replace(" ", "_")
            np.testing.assert_allclose(
                np.asarray(wsi_small.images[f"res_vs_{safe}"]),
                np.asarray(wsi_small.images[f"ref_vs_{safe}"]),
                atol=1e-6,
            )
    finally:
        for k in list(wsi_small.images.keys()):
            if k.startswith(("ref_vs_", "res_vs_")):
                del wsi_small.images[k]


# ── feature_extraction checkpointing ──────────────────────────────────────────


def test_feature_extraction_interrupt_resume_and_validation(wsi_small, tmp_path: Path):
    class DeterministicEncoder(torch.nn.Module):
        def forward(self, x):
            # Deterministic per-image mean across spatial dims -> (B, 3)
            return x.float().mean(dim=(-2, -1))

    from torchvision.transforms.v2 import Compose, ToDtype, ToImage

    tf = Compose([ToImage(), ToDtype(dtype=torch.float32, scale=True)])
    ckpt_dir = tmp_path / "feat_ckpt"

    # Reject shuffle=True / drop_last=True with checkpoint
    with pytest.raises(ValueError, match="shuffle"):
        zs.tl.feature_extraction(
            wsi_small,
            DeterministicEncoder(),
            transform=tf,
            checkpoint=ckpt_dir,
            shuffle=True,
            pbar=False,
        )
    with pytest.raises(ValueError, match="drop_last"):
        zs.tl.feature_extraction(
            wsi_small,
            DeterministicEncoder(),
            transform=tf,
            checkpoint=ckpt_dir,
            drop_last=True,
            pbar=False,
        )

    try:
        ref = zs.tl.feature_extraction(
            wsi_small,
            DeterministicEncoder(),
            model_name="det_enc",
            transform=tf,
            batch_size=8,
            pbar=False,
            key_added="ref_det_feats",
            return_features=True,
        )

        interrupter, _ = _interrupt_model(
            DeterministicEncoder(), "forward", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.tl.feature_extraction(
                wsi_small,
                interrupter,
                model_name="det_enc",
                transform=tf,
                batch_size=4,
                pbar=False,
                key_added="res_det_feats",
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        # Resume with different batch_size (7)
        res = zs.tl.feature_extraction(
            wsi_small,
            DeterministicEncoder(),
            model_name="det_enc",
            transform=tf,
            batch_size=7,
            pbar=False,
            key_added="res_det_feats",
            return_features=True,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        np.testing.assert_allclose(res, ref, atol=1e-6)

        # Re-running completed checkpoint skips inference
        spy, spy_counter = _interrupt_model(
            DeterministicEncoder(), "forward", fail_after=1
        )
        res_reload = zs.tl.feature_extraction(
            wsi_small,
            spy,
            model_name="det_enc",
            transform=tf,
            batch_size=8,
            pbar=False,
            key_added="res_det_feats_reload",
            return_features=True,
            checkpoint=ckpt_dir,
        )
        assert spy_counter["calls"] == 0
        np.testing.assert_allclose(res_reload, ref, atol=1e-6)
    finally:
        for k in ("ref_det_feats", "res_det_feats", "res_det_feats_reload"):
            if k in wsi_small.tables:
                del wsi_small.tables[k]


# ── tile_prediction checkpointing ─────────────────────────────────────────────


def test_tile_prediction_interrupt_and_resume(wsi_small, tmp_path: Path):
    ckpt_dir = tmp_path / "tile_pred_ckpt"
    orig_cols = list(wsi_small.shapes["tiles"].columns)
    pred_cols = list(MockTileModel.columns)

    try:
        zs.tl.tile_prediction(
            wsi_small,
            model=MockTileModel(),
            batch_size=8,
            pbar=False,
        )
        expected = {
            col: wsi_small.shapes["tiles"][col].to_numpy().copy() for col in pred_cols
        }

        # Drop predicted columns before testing resumed run
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][orig_cols].copy()

        interrupter, _ = _interrupt_model(MockTileModel(), "predict", fail_after=2)
        with pytest.raises(KeyboardInterrupt):
            zs.tl.tile_prediction(
                wsi_small,
                model=interrupter,
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        zs.tl.tile_prediction(
            wsi_small,
            model=MockTileModel(),
            batch_size=9,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        for col, exp in expected.items():
            np.testing.assert_allclose(wsi_small.shapes["tiles"][col].to_numpy(), exp)

        # Re-run completed checkpoint skips model calls
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][orig_cols].copy()
        spy, spy_counter = _interrupt_model(MockTileModel(), "predict", fail_after=1)
        zs.tl.tile_prediction(
            wsi_small,
            model=spy,
            batch_size=8,
            pbar=False,
            checkpoint=ckpt_dir,
        )
        assert spy_counter["calls"] == 0
        for col, exp in expected.items():
            np.testing.assert_allclose(wsi_small.shapes["tiles"][col].to_numpy(), exp)
    finally:
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][orig_cols].copy()


# ── seg.cells checkpointing (with features + async postprocess_workers) ───────


def test_seg_cells_interrupt_resume_with_features_and_workers(
    wsi_small, tmp_path: Path
):
    ckpt_dir = tmp_path / "cells_ckpt"
    try:
        zs.seg.cells(
            wsi_small,
            model=_DeterministicCellTypeModel(),
            batch_size=4,
            extract_features=True,
            pbar=False,
            key_added="ref_cells_ckpt",
        )
        ref_cells = wsi_small.shapes["ref_cells_ckpt"]
        ref_feats = wsi_small.tables["ref_cells_ckpt_features"].X

        # Interrupt mid-run with postprocess_workers=2
        interrupter, _ = _interrupt_model(
            _DeterministicCellTypeModel(), "segment", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.seg.cells(
                wsi_small,
                model=interrupter,
                batch_size=4,
                extract_features=True,
                postprocess_workers=2,
                pbar=False,
                key_added="res_cells_ckpt",
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        # Resume with different batch_size and postprocess_workers=0
        zs.seg.cells(
            wsi_small,
            model=_DeterministicCellTypeModel(),
            batch_size=6,
            extract_features=True,
            postprocess_workers=0,
            pbar=False,
            key_added="res_cells_ckpt",
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        res_cells = wsi_small.shapes["res_cells_ckpt"]
        res_feats = wsi_small.tables["res_cells_ckpt_features"].X

        assert len(res_cells) == len(ref_cells)
        assert res_cells["cell_id"].is_unique
        assert res_feats.shape == ref_feats.shape
        np.testing.assert_allclose(res_feats, ref_feats, atol=1e-6)

        # Completed checkpoint skips inference
        spy, spy_counter = _interrupt_model(
            _DeterministicCellTypeModel(), "segment", fail_after=1
        )
        zs.seg.cells(
            wsi_small,
            model=spy,
            batch_size=4,
            extract_features=True,
            pbar=False,
            key_added="res_cells_reload",
            checkpoint=ckpt_dir,
        )
        assert spy_counter["calls"] == 0
        assert len(wsi_small.shapes["res_cells_reload"]) == len(ref_cells)
    finally:
        for k in ("ref_cells_ckpt", "res_cells_ckpt", "res_cells_reload"):
            if k in wsi_small.shapes:
                del wsi_small.shapes[k]
            if f"{k}_features" in wsi_small.tables:
                del wsi_small.tables[f"{k}_features"]


# ── seg.semantic & seg.artifact checkpointing ─────────────────────────────────


def test_seg_semantic_interrupt_and_resume(wsi_small, tmp_path: Path):
    ckpt_dir = tmp_path / "sem_ckpt"
    try:
        zs.seg.semantic(
            wsi_small,
            model=MockSemanticSegmentationModel(normal_prob=0.2),
            batch_size=4,
            pbar=False,
            key_added="ref_sem_ckpt",
        )
        ref_shapes = wsi_small.shapes["ref_sem_ckpt"]

        interrupter, _ = _interrupt_model(
            MockSemanticSegmentationModel(normal_prob=0.2), "segment", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.seg.semantic(
                wsi_small,
                model=interrupter,
                batch_size=4,
                pbar=False,
                key_added="res_sem_ckpt",
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        zs.seg.semantic(
            wsi_small,
            model=MockSemanticSegmentationModel(normal_prob=0.2),
            batch_size=6,
            pbar=False,
            key_added="res_sem_ckpt",
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        res_shapes = wsi_small.shapes["res_sem_ckpt"]
        assert len(res_shapes) == len(ref_shapes)
        assert sorted(res_shapes["class"].tolist()) == sorted(
            ref_shapes["class"].tolist()
        )

        # Completed checkpoint skips inference
        spy, spy_counter = _interrupt_model(
            MockSemanticSegmentationModel(normal_prob=0.2), "segment", fail_after=1
        )
        zs.seg.semantic(
            wsi_small,
            model=spy,
            batch_size=4,
            pbar=False,
            key_added="res_sem_reload",
            checkpoint=ckpt_dir,
        )
        assert spy_counter["calls"] == 0
        assert len(wsi_small.shapes["res_sem_reload"]) == len(ref_shapes)
    finally:
        for k in ("ref_sem_ckpt", "res_sem_ckpt", "res_sem_reload"):
            if k in wsi_small.shapes:
                del wsi_small.shapes[k]


# ── Regression tests from adversarial review ──────────────────────────────────


def test_fingerprint_model_includes_model_path_with_registry_string(tmp_path: Path):
    from lazyslide._checkpoint import fingerprint_model

    w1 = tmp_path / "weights_v1.pt"
    w2 = tmp_path / "weights_v2.pt"
    w1.write_bytes(b"weights-v1")
    w2.write_bytes(b"weights-v2-longer")

    fp1, _ = fingerprint_model("uni", model_path=w1)
    fp2, _ = fingerprint_model("uni", model_path=w2)
    assert "model_path" in fp1
    assert fp1 != fp2


def test_cow_accumulator_numeric_block_order_and_readonly_finalize(tmp_path: Path):
    acc = COWBlockAccumulator(
        tmp_path / "blocks",
        (120, 40),
        n_channels=1,
        channels_last=False,
        block_size=10,
    )
    # Touch block row 2 (y=20) and block row 10 (y=100)
    tile = np.ones((1, 5, 5), dtype=np.float32)
    w = np.ones((5, 5), dtype=np.float32)
    acc.add_tile(100, 0, tile * 10.0, w)
    acc.add_tile(20, 0, tile * 2.0, w)
    new_active, superseded = acc.flush_dirty(1)
    acc.commit_dirty(new_active, superseded)

    y_starts = [bounds[0] for _, bounds in acc.iter_normalized_blocks()]
    assert y_starts == [20, 100]

    final = acc.finalize_to_memmap(tmp_path / "final.npy")
    assert not final.flags.writeable
    assert float(final[0, 20, 0]) == pytest.approx(2.0)
    assert float(final[0, 100, 0]) == pytest.approx(10.0)


def test_virtual_stain_canvas_tiles_with_output_mpp(wsi_small):
    class RescaledMarkerModel(MockMarkerMapModel):
        output_mpp = 1.0  # force non-identity scale relative to tile_spec.mpp

    try:
        virtual_stain(
            wsi_small,
            model=RescaledMarkerModel(),
            image_key="mpp_slide",
            canvas="slide",
            batch_size=8,
            pbar=False,
        )
        virtual_stain(
            wsi_small,
            model=RescaledMarkerModel(),
            image_key="mpp_tiles",
            canvas="tiles",
            batch_size=8,
            pbar=False,
        )
        slide_img = wsi_small.images["mpp_slide"]
        tiles_img = wsi_small.images["mpp_tiles"]
        assert tiles_img.shape[1] <= slide_img.shape[1]
        assert tiles_img.shape[2] <= slide_img.shape[2]

        t_slide = get_transformation(slide_img, "global").to_affine_matrix(
            ("x", "y"), ("x", "y")
        )
        t_tiles = get_transformation(tiles_img, "global").to_affine_matrix(
            ("x", "y"), ("x", "y")
        )
        # Scale factors must match
        np.testing.assert_allclose(t_tiles[0, 0], t_slide[0, 0], rtol=1e-6)
        np.testing.assert_allclose(t_tiles[1, 1], t_slide[1, 1], rtol=1e-6)

        # Sampled interior pixel must match at the same global coordinate
        ty, tx = tiles_img.shape[1] // 2, tiles_img.shape[2] // 2
        gx = t_tiles[0, 0] * tx + t_tiles[0, 2]
        gy = t_tiles[1, 1] * ty + t_tiles[1, 2]
        sx = round((gx - t_slide[0, 2]) / t_slide[0, 0])
        sy = round((gy - t_slide[1, 2]) / t_slide[1, 1])
        np.testing.assert_allclose(
            np.asarray(tiles_img[:, ty, tx]),
            np.asarray(slide_img[:, sy, sx]),
            atol=1e-5,
        )
    finally:
        for k in ("mpp_slide", "mpp_tiles"):
            if k in wsi_small.images:
                del wsi_small.images[k]


def test_virtual_stain_dense_mid_batch_interrupt_no_double_accum(
    wsi_small, tmp_path: Path, monkeypatch
):
    ckpt_dir = tmp_path / "dense_midbatch"
    try:
        virtual_stain(
            wsi_small,
            model=MockMarkerMapModel(),
            image_key="ref_midbatch",
            canvas="tiles",
            batch_size=4,
            pbar=False,
        )

        orig_add_tile = COWBlockAccumulator.add_tile
        calls = {"n": 0}

        def interrupting_add_tile(self, *args, **kwargs):
            calls["n"] += 1
            # Interrupt mid-batch (after 2 tiles of batch 2, when batch_size=4)
            if calls["n"] == 6:
                raise KeyboardInterrupt("mid-batch interrupt")
            return orig_add_tile(self, *args, **kwargs)

        monkeypatch.setattr(COWBlockAccumulator, "add_tile", interrupting_add_tile)
        with pytest.raises(KeyboardInterrupt, match="mid-batch"):
            virtual_stain(
                wsi_small,
                model=MockMarkerMapModel(),
                image_key="res_midbatch",
                canvas="tiles",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        monkeypatch.setattr(COWBlockAccumulator, "add_tile", orig_add_tile)
        virtual_stain(
            wsi_small,
            model=MockMarkerMapModel(),
            image_key="res_midbatch",
            canvas="tiles",
            batch_size=4,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        np.testing.assert_allclose(
            np.asarray(wsi_small.images["res_midbatch"]),
            np.asarray(wsi_small.images["ref_midbatch"]),
            atol=1e-6,
        )
    finally:
        for k in ("ref_midbatch", "res_midbatch"):
            if k in wsi_small.images:
                del wsi_small.images[k]


def test_seg_cells_mid_future_interrupt_and_same_runner_retry(
    wsi_small, tmp_path: Path, monkeypatch
):
    from concurrent.futures import Future

    from lazyslide.segmentation._seg_runner import CellSegmentationRunner

    ckpt_dir = tmp_path / "cells_future_int"
    ref_runner = CellSegmentationRunner(
        wsi=wsi_small,
        model=_DeterministicCellTypeModel(),
        tile_key="tiles",
        batch_size=4,
        extract_features=True,
        pbar=False,
    )
    ref_cells, ref_feats, _ = ref_runner.run()

    runner = CellSegmentationRunner(
        wsi=wsi_small,
        model=_DeterministicCellTypeModel(),
        tile_key="tiles",
        batch_size=2,
        extract_features=True,
        postprocess_workers=2,
        pbar=False,
        checkpoint=ckpt_dir,
        checkpoint_interval=0,
    )

    orig_result = Future.result
    seen = {"n": 0}

    def interrupting_result(self, timeout=None):
        seen["n"] += 1
        if seen["n"] == 2:
            raise KeyboardInterrupt("interrupt while awaiting future")
        return orig_result(self, timeout=timeout)

    monkeypatch.setattr(Future, "result", interrupting_result)
    with pytest.raises(KeyboardInterrupt, match="awaiting future"):
        runner.run()

    # Retry on the SAME runner instance (verifies class_names wasn't mutated)
    monkeypatch.setattr(Future, "result", orig_result)
    res_cells, res_feats, _ = runner.run()
    assert len(res_cells) == len(ref_cells)
    assert res_cells["cell_id"].is_unique
    np.testing.assert_allclose(res_feats, ref_feats, atol=1e-6)


def test_seg_cells_zero_cells_checkpoint_and_reload(wsi_small, tmp_path: Path):
    from lazyslide_models import SegmentationOutput

    class EmptyCellModel(MockCellTypeSegmentationModel):
        def segment(self, image):
            b, _, h, w = image.shape
            return SegmentationOutput(
                probability_map=None,
                instance_map=torch.zeros((b, h, w), dtype=torch.int32),
                patch_token_map=None,
                classes=self.classes,
            )

    ckpt_dir = tmp_path / "zero_cells"
    try:
        zs.seg.cells(
            wsi_small,
            model=EmptyCellModel(),
            batch_size=4,
            extract_features=True,
            pbar=False,
            key_added="zero_cells_run",
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        assert "zero_cells_run" not in wsi_small.shapes

        # Reload completed empty checkpoint with zero inference calls
        spy, counter = _interrupt_model(EmptyCellModel(), "segment", fail_after=1)
        zs.seg.cells(
            wsi_small,
            model=spy,
            batch_size=4,
            extract_features=True,
            pbar=False,
            key_added="zero_cells_reload",
            checkpoint=ckpt_dir,
        )
        assert counter["calls"] == 0
        assert "zero_cells_reload" not in wsi_small.shapes
    finally:
        for k in ("zero_cells_run", "zero_cells_reload"):
            if k in wsi_small.shapes:
                del wsi_small.shapes[k]
            if f"{k}_features" in wsi_small.tables:
                del wsi_small.tables[f"{k}_features"]


def test_feature_extraction_dense_interrupt_and_resume(wsi_small, tmp_path: Path):
    from lazyslide_models.base import DenseTokens
    from torchvision.transforms.v2 import Compose, ToDtype, ToImage

    class DeterministicViT(torch.nn.Module):
        model = None
        name = "det_vit"
        grid_size = (2, 2)
        patch_size = (16, 16)

        def get_transform(self):
            return Compose([ToImage(), ToDtype(dtype=torch.float32, scale=True)])

        def try_compile(self, **compile_kws):
            return self

        def encode_image(self, image):
            return image.float().mean(dim=(-2, -1))

        def encode_image_dense(self, image):
            # Return DenseTokens(cls_token (B, 3), patch_tokens (B, 4, 3))
            cls_tok = image.float().mean(dim=(-2, -1))
            patches = cls_tok.unsqueeze(1).repeat(1, 4, 1) + torch.arange(
                4, dtype=torch.float32, device=cls_tok.device
            ).view(1, 4, 1)
            return DenseTokens(cls_token=cls_tok, patch_tokens=patches)

    ckpt_dir = tmp_path / "dense_feat_ckpt"
    try:
        ref_feat, ref_dense = zs.tl.feature_extraction(
            wsi_small,
            DeterministicViT(),
            batch_size=8,
            dense=True,
            pool_mode="cls",
            pbar=False,
            key_added="ref_dense_f",
            return_features=True,
        )

        interrupter, _ = _interrupt_model(
            DeterministicViT(), "encode_image_dense", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.tl.feature_extraction(
                wsi_small,
                interrupter,
                batch_size=4,
                dense=True,
                pool_mode="cls",
                pbar=False,
                key_added="res_dense_f",
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        res_feat, res_dense = zs.tl.feature_extraction(
            wsi_small,
            DeterministicViT(),
            batch_size=6,
            dense=True,
            pool_mode="cls",
            pbar=False,
            key_added="res_dense_f",
            return_features=True,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        np.testing.assert_allclose(res_feat, ref_feat, atol=1e-6)
        np.testing.assert_allclose(res_dense, ref_dense, atol=1e-6)
    finally:
        for k in (
            "ref_dense_f",
            "ref_dense_f_dense",
            "res_dense_f",
            "res_dense_f_dense",
        ):
            if k in wsi_small.tables:
                del wsi_small.tables[k]
        if "tiles_dense" in wsi_small.shapes:
            del wsi_small.shapes["tiles_dense"]


def test_crash_during_finalization_resume(wsi_small, tmp_path: Path):
    """Simulate a crash after all tiles are processed but before mark_completed."""
    ckpt_dir = tmp_path / "finalization_crash"
    try:
        virtual_stain(
            wsi_small,
            model=MockMarkerMapModel(),
            image_key="fin_run",
            canvas="tiles",
            batch_size=8,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        ref = np.asarray(wsi_small.images["fin_run"]).copy()

        # Revert manifest status to in_progress (next_tile_idx == n_tiles) and delete final.npy
        manifest_path = ckpt_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["state"]["status"] = "in_progress"
        manifest_path.write_text(json.dumps(manifest))
        (ckpt_dir / "final.npy").unlink()

        spy, counter = _interrupt_model(MockMarkerMapModel(), "predict", fail_after=1)
        virtual_stain(
            wsi_small,
            model=spy,
            image_key="fin_resumed",
            canvas="tiles",
            batch_size=8,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        assert counter["calls"] == 0
        np.testing.assert_allclose(
            np.asarray(wsi_small.images["fin_resumed"]), ref, atol=1e-6
        )
    finally:
        for k in ("fin_run", "fin_resumed"):
            if k in wsi_small.images:
                del wsi_small.images[k]


def test_seg_artifact_interrupt_and_resume(wsi_small, tmp_path: Path):
    ckpt_dir = tmp_path / "artifact_ckpt"
    try:
        zs.seg.artifact(
            wsi_small,
            tile_key="tiles",
            model=MockSemanticSegmentationModel(normal_prob=0.2),
            batch_size=4,
            pbar=False,
            key_added="ref_art_ckpt",
        )
        ref_shapes = wsi_small.shapes["ref_art_ckpt"]

        interrupter, _ = _interrupt_model(
            MockSemanticSegmentationModel(normal_prob=0.2), "segment", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.seg.artifact(
                wsi_small,
                tile_key="tiles",
                model=interrupter,
                batch_size=4,
                pbar=False,
                key_added="res_art_ckpt",
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        zs.seg.artifact(
            wsi_small,
            tile_key="tiles",
            model=MockSemanticSegmentationModel(normal_prob=0.2),
            batch_size=6,
            pbar=False,
            key_added="res_art_ckpt",
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        res_shapes = wsi_small.shapes["res_art_ckpt"]
        assert len(res_shapes) == len(ref_shapes)
        assert sorted(res_shapes["class"].tolist()) == sorted(
            ref_shapes["class"].tolist()
        )
    finally:
        for k in ("ref_art_ckpt", "res_art_ckpt"):
            if k in wsi_small.shapes:
                del wsi_small.shapes[k]


from lazyslide_models import DecisionModel as _DecisionModelBase


class _DeterministicDecisionModel(_DecisionModelBase):
    """Deterministic image DecisionModel for checkpoint tests."""

    input_type = "image"

    def __init__(self, *, return_logits: bool = True):
        self.model = torch.nn.Identity()
        self.return_logits = return_logits
        self.calls = 0

    @property
    def name(self) -> str:
        return "det_decision"

    def to(self, device):
        return self

    def get_transform(self):
        return None

    def decide(self, images, questions, **kwargs):
        from lazyslide_models import Choice, DecisionResult, Score, YesNo

        self.calls += 1
        b = len(images)
        if isinstance(images, torch.Tensor):
            means = images.float().reshape(b, -1).mean(dim=1).cpu().numpy()
        else:
            means = np.asarray(
                [np.asarray(im, dtype=np.float32).mean() for im in images],
                dtype=np.float32,
            )
        # Scale deterministically into [0.05, 0.95]
        s = (means % 1.0) * 0.9 + 0.05
        out = {}
        for q_name, q in questions.items():
            if isinstance(q, Choice):
                opts = list(q.normalized_options(include_other=True).keys())
                k = len(opts)
                raw = np.stack(
                    [np.abs(np.sin(s * (i + 1) + 0.3 * i)) + 0.1 for i in range(k)],
                    axis=1,
                ).astype(np.float32)
                probs = raw / raw.sum(axis=1, keepdims=True)
                logits = np.log(probs + 1e-6) if self.return_logits else None
                out[q_name] = DecisionResult.from_choice_probs(
                    probs, opts, logits=logits
                )
            elif isinstance(q, YesNo):
                p_yes = s.astype(np.float32)
                logits = np.log(p_yes / (1.0 - p_yes)) if self.return_logits else None
                out[q_name] = DecisionResult.from_yes_no_probs(p_yes, logits=logits)
            elif isinstance(q, Score):
                k = len(q.scale_values)
                raw = np.stack(
                    [np.abs(np.cos(s * (i + 1))) + 0.1 for i in range(k)],
                    axis=1,
                ).astype(np.float32)
                probs = raw / raw.sum(axis=1, keepdims=True)
                logits = np.log(probs + 1e-6) if self.return_logits else None
                out[q_name] = DecisionResult.from_score_probs(
                    probs, q.scale_values, options=q.option_ids, logits=logits
                )
        return out


def test_tile_decision_interrupt_resume_and_reload(wsi_small, tmp_path: Path):
    from lazyslide_models import Choice, Score, YesNo

    questions = {
        "tissue": Choice("Tissue?", ["tumor", "stroma", "normal"], allow_other=True),
        "necrosis": YesNo("Necrosis?"),
        "grade": Score("Grade?", {0: "none", 1: "mild", 2: "severe"}),
    }
    ckpt_dir = tmp_path / "decision_ckpt"
    tile_cols_before = list(wsi_small["tiles"].columns)

    try:
        zs.tl.tile_decision(
            wsi_small,
            model=_DeterministicDecisionModel(),
            questions=questions,
            key_added="dec_ref",
            batch_size=4,
            pbar=False,
        )
        ref_adata = wsi_small.tables["dec_ref"].copy()
        ref_labels = wsi_small["tiles"]["tissue_label"].copy()
        ref_prob = wsi_small["tiles"]["tissue_prob"].copy()
        ref_nec = wsi_small["tiles"]["necrosis"].copy()
        ref_grade = wsi_small["tiles"]["grade"].copy()

        interrupter, _ = _interrupt_model(
            _DeterministicDecisionModel(), "decide", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.tl.tile_decision(
                wsi_small,
                model=interrupter,
                questions=questions,
                key_added="dec_res",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        # Resume with different batch_size
        zs.tl.tile_decision(
            wsi_small,
            model=_DeterministicDecisionModel(),
            questions=questions,
            key_added="dec_res",
            batch_size=6,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        res_adata = wsi_small.tables["dec_res"]
        np.testing.assert_allclose(res_adata.X, ref_adata.X, atol=1e-6)
        assert list(wsi_small["tiles"]["tissue_label"]) == list(ref_labels)
        np.testing.assert_allclose(
            wsi_small["tiles"]["tissue_prob"], ref_prob, atol=1e-6
        )
        np.testing.assert_allclose(wsi_small["tiles"]["necrosis"], ref_nec, atol=1e-6)
        np.testing.assert_allclose(wsi_small["tiles"]["grade"], ref_grade, atol=1e-6)
        for k in ref_adata.obsm:
            np.testing.assert_allclose(
                np.asarray(res_adata.obsm[k]), np.asarray(ref_adata.obsm[k]), atol=1e-6
            )

        # Reload completed checkpoint without calling model.decide
        spy = _DeterministicDecisionModel()
        zs.tl.tile_decision(
            wsi_small,
            model=spy,
            questions=questions,
            key_added="dec_reload",
            batch_size=4,
            pbar=False,
            checkpoint=ckpt_dir,
        )
        assert spy.calls == 0
        np.testing.assert_allclose(
            wsi_small.tables["dec_reload"].X, ref_adata.X, atol=1e-6
        )
    finally:
        for k in ("dec_ref", "dec_res", "dec_reload"):
            if k in wsi_small.tables:
                del wsi_small.tables[k]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]


def test_tile_decision_tile_mask_resume_and_mismatch(wsi_small, tmp_path: Path):
    n_tiles = len(wsi_small["tiles"])
    mask = np.zeros(n_tiles, dtype=bool)
    mask[::2] = True
    ckpt_dir = tmp_path / "decision_mask_ckpt"
    tile_cols_before = list(wsi_small["tiles"].columns)

    try:
        zs.tl.tile_decision(
            wsi_small,
            model=_DeterministicDecisionModel(),
            question="Is tumor present?",
            tile_mask=mask,
            key_added="mask_ref",
            batch_size=3,
            pbar=False,
            modality="H&E",
        )
        ref_X = wsi_small.tables["mask_ref"].X.copy()

        interrupter, _ = _interrupt_model(
            _DeterministicDecisionModel(), "decide", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.tl.tile_decision(
                wsi_small,
                model=interrupter,
                question="Is tumor present?",
                tile_mask=mask,
                key_added="mask_res",
                batch_size=3,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
                modality="H&E",
            )

        # Mismatched tile_mask raises CheckpointMismatchError
        with pytest.raises(CheckpointMismatchError):
            zs.tl.tile_decision(
                wsi_small,
                model=_DeterministicDecisionModel(),
                question="Is tumor present?",
                tile_mask=~mask,
                key_added="mask_res",
                batch_size=3,
                pbar=False,
                checkpoint=ckpt_dir,
                modality="H&E",
            )

        # Mismatched model_kwargs raises CheckpointMismatchError
        with pytest.raises(CheckpointMismatchError):
            zs.tl.tile_decision(
                wsi_small,
                model=_DeterministicDecisionModel(),
                question="Is tumor present?",
                tile_mask=mask,
                key_added="mask_res",
                batch_size=3,
                pbar=False,
                checkpoint=ckpt_dir,
                modality="IHC",
            )

        # Mismatched question raises CheckpointMismatchError
        with pytest.raises(CheckpointMismatchError):
            zs.tl.tile_decision(
                wsi_small,
                model=_DeterministicDecisionModel(),
                question="Different question?",
                tile_mask=mask,
                key_added="mask_res",
                batch_size=3,
                pbar=False,
                checkpoint=ckpt_dir,
                modality="H&E",
            )

        # Resume with matching params succeeds and matches reference
        zs.tl.tile_decision(
            wsi_small,
            model=_DeterministicDecisionModel(),
            question="Is tumor present?",
            tile_mask=mask,
            key_added="mask_res",
            batch_size=4,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
            modality="H&E",
        )
        np.testing.assert_allclose(
            wsi_small.tables["mask_res"].X, ref_X, atol=1e-6, equal_nan=True
        )
        assert np.all(np.isnan(wsi_small.tables["mask_res"].X[~mask]))

        # Overwrite with different mask succeeds
        zs.tl.tile_decision(
            wsi_small,
            model=_DeterministicDecisionModel(),
            question="Is tumor present?",
            tile_mask=~mask,
            key_added="mask_overwrite",
            batch_size=4,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_mode="overwrite",
            modality="H&E",
        )
        assert np.all(np.isnan(wsi_small.tables["mask_overwrite"].X[mask]))
        assert np.all(~np.isnan(wsi_small.tables["mask_overwrite"].X[~mask]))
    finally:
        for k in ("mask_ref", "mask_res", "mask_overwrite"):
            if k in wsi_small.tables:
                del wsi_small.tables[k]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]


def test_tile_decision_all_masked_checkpoint_and_reload(wsi_small, tmp_path: Path):
    n_tiles = len(wsi_small["tiles"])
    mask = np.zeros(n_tiles, dtype=bool)
    ckpt_dir = tmp_path / "decision_empty_mask_ckpt"
    tile_cols_before = list(wsi_small["tiles"].columns)

    try:
        spy1 = _DeterministicDecisionModel()
        zs.tl.tile_decision(
            wsi_small,
            model=spy1,
            question="Tissue?",
            options=["a", "b"],
            tile_mask=mask,
            key_added="empty_mask_run",
            pbar=False,
            checkpoint=ckpt_dir,
        )
        assert spy1.calls == 0
        assert wsi_small.tables["empty_mask_run"].X.shape == (n_tiles, 2)
        assert np.all(np.isnan(wsi_small.tables["empty_mask_run"].X))

        spy2 = _DeterministicDecisionModel()
        del wsi_small.tables["empty_mask_run"]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]
        zs.tl.tile_decision(
            wsi_small,
            model=spy2,
            question="Tissue?",
            options=["a", "b"],
            tile_mask=mask,
            key_added="empty_mask_run",
            pbar=False,
            checkpoint=ckpt_dir,
        )
        assert spy2.calls == 0
        assert wsi_small.tables["empty_mask_run"].X.shape == (n_tiles, 2)
        assert np.all(np.isnan(wsi_small.tables["empty_mask_run"].X))
    finally:
        if "empty_mask_run" in wsi_small.tables:
            del wsi_small.tables["empty_mask_run"]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]


def test_tile_decision_sigterm_and_resume(wsi_small, tmp_path: Path):
    ckpt_dir = tmp_path / "decision_sigterm_ckpt"
    tile_cols_before = list(wsi_small["tiles"].columns)

    sig_model = _DeterministicDecisionModel()
    orig_decide = sig_model.decide

    def _sigterm_decide(images, questions, **kwargs):
        out = orig_decide(images, questions, **kwargs)
        if sig_model.calls == 1:
            signal.raise_signal(signal.SIGTERM)
        return out

    sig_model.decide = _sigterm_decide

    try:
        with pytest.raises(CheckpointInterrupted):
            zs.tl.tile_decision(
                wsi_small,
                model=sig_model,
                question="Necrosis?",
                key_added="sig_dec",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=9999.0,
            )

        manifest = json.loads((ckpt_dir / "manifest.json").read_text())
        assert manifest["state"]["status"] == "in_progress"
        assert manifest["state"]["next_tile_idx"] == 4

        zs.tl.tile_decision(
            wsi_small,
            model=_DeterministicDecisionModel(),
            question="Necrosis?",
            key_added="sig_dec",
            batch_size=4,
            pbar=False,
            checkpoint=ckpt_dir,
            checkpoint_interval=0,
        )
        assert wsi_small.tables["sig_dec"].X.shape == (len(wsi_small["tiles"]), 2)
        assert np.all(~np.isnan(wsi_small.tables["sig_dec"].X))
    finally:
        if "sig_dec" in wsi_small.tables:
            del wsi_small.tables["sig_dec"]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]


def test_tile_decision_reordered_questions_and_options_mismatch(
    wsi_small, tmp_path: Path
):
    from lazyslide_models import Choice, YesNo

    ckpt_dir = tmp_path / "decision_order_ckpt"
    tile_cols_before = list(wsi_small["tiles"].columns)

    try:
        interrupter, _ = _interrupt_model(
            _DeterministicDecisionModel(), "decide", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.tl.tile_decision(
                wsi_small,
                model=interrupter,
                questions={
                    "tissue": Choice("Tissue?", ["tumor", "stroma"]),
                    "necrosis": YesNo("Necrosis?"),
                },
                key_added="order_dec",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
            )

        # Reordered questions dict keys must raise CheckpointMismatchError
        with pytest.raises(CheckpointMismatchError):
            zs.tl.tile_decision(
                wsi_small,
                model=_DeterministicDecisionModel(),
                questions={
                    "necrosis": YesNo("Necrosis?"),
                    "tissue": Choice("Tissue?", ["tumor", "stroma"]),
                },
                key_added="order_dec",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
            )

        # Reordered Choice options must raise CheckpointMismatchError
        with pytest.raises(CheckpointMismatchError):
            zs.tl.tile_decision(
                wsi_small,
                model=_DeterministicDecisionModel(),
                questions={
                    "tissue": Choice("Tissue?", ["stroma", "tumor"]),
                    "necrosis": YesNo("Necrosis?"),
                },
                key_added="order_dec",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
            )
    finally:
        if "order_dec" in wsi_small.tables:
            del wsi_small.tables["order_dec"]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]


def test_tile_decision_opaque_model_kwargs_warns_and_resumes(wsi_small, tmp_path: Path):
    class _OpaqueCfg:
        pass

    ckpt_dir = tmp_path / "decision_opaque_kwargs_ckpt"
    tile_cols_before = list(wsi_small["tiles"].columns)

    try:
        interrupter, _ = _interrupt_model(
            _DeterministicDecisionModel(), "decide", fail_after=2
        )
        with pytest.raises(KeyboardInterrupt):
            zs.tl.tile_decision(
                wsi_small,
                model=interrupter,
                question="Necrosis?",
                key_added="opaque_dec",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
                cfg=_OpaqueCfg(),
            )

        # A fresh _OpaqueCfg instance (different memory address) warns and resumes cleanly
        with pytest.warns(UserWarning, match="Non-JSON-serializable model_kwargs"):
            zs.tl.tile_decision(
                wsi_small,
                model=_DeterministicDecisionModel(),
                question="Necrosis?",
                key_added="opaque_dec",
                batch_size=4,
                pbar=False,
                checkpoint=ckpt_dir,
                checkpoint_interval=0,
                cfg=_OpaqueCfg(),
            )
        assert wsi_small.tables["opaque_dec"].X.shape == (len(wsi_small["tiles"]), 2)
    finally:
        if "opaque_dec" in wsi_small.tables:
            del wsi_small.tables["opaque_dec"]
        wsi_small.shapes["tiles"] = wsi_small.shapes["tiles"][tile_cols_before]


def test_tile_decision_chunk_roundtrip_string_dtype_and_optional_fields(
    tmp_path: Path,
):
    from lazyslide_models import DecisionResult

    from lazyslide.tools._decision import (
        _load_decision_chunks,
        _write_decision_chunk,
    )

    chunks_dir = tmp_path / "chunks"
    q_names = ["obj_scalars", "continuous_score"]
    obj_vals = np.empty(3, dtype=object)
    obj_vals[:] = [np.int64(1), "label", None]

    chunk_results = {
        "obj_scalars": DecisionResult(
            values=obj_vals, probs=None, confidence=None, options=None, logits=None
        ),
        "continuous_score": DecisionResult(
            values=np.array([0.25, 0.5, 0.75], dtype=np.float32),
            probs=None,
            confidence=None,
            options=None,
            logits=None,
        ),
    }
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        q_names.append("str_dtype")
        chunk_results["str_dtype"] = DecisionResult(
            values=np.array(["a", "b", "c"], dtype=np.dtypes.StringDType()),
            probs=None,
            confidence=None,
            options=("a", "b", "c"),
            logits=None,
        )

    name = _write_decision_chunk(chunks_dir, 1, q_names, chunk_results)
    loaded = _load_decision_chunks(chunks_dir, [name], q_names)

    assert list(loaded["obj_scalars"].values) == [1, "label", None]
    assert loaded["obj_scalars"].probs is None
    assert loaded["obj_scalars"].logits is None
    assert loaded["obj_scalars"].options is None
    np.testing.assert_allclose(
        loaded["continuous_score"].values, [0.25, 0.5, 0.75], atol=1e-6
    )
    if "str_dtype" in loaded:
        assert list(loaded["str_dtype"].values) == ["a", "b", "c"]
        assert loaded["str_dtype"].options == ("a", "b", "c")
