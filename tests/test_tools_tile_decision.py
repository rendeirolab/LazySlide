"""Tests for zs.tl.tile_decision and lazyslide_models decision integration."""

from __future__ import annotations

import json
from typing import Any, ClassVar

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import torch
from lazyslide_models import (
    MODEL_REGISTRY,
    Choice,
    DecisionModel,
    DecisionResult,
    QuestionPrimitive,
    Score,
    YesNo,
)
from shapely import box
from wsidata import WSIData
from wsidata.io import add_shapes

import lazyslide as zs
from lazyslide.tools import tile_decision


class _SyntheticProps:
    n_level = 1
    level_downsample = (1.0,)
    level_shape = ((256, 256),)
    mpp = 0.5
    bounds = (0, 0, 256, 256)

    def to_dict(self):
        return {}


class _SyntheticReader:
    properties = _SyntheticProps()

    def detach_reader(self):
        pass

    def get_region(self, x, y, width, height, level=0, **kwargs):
        # Deterministic per-tile intensity based on tile x coordinate.
        val = int((x + y) % 256)
        return np.full((height, width, 3), val, dtype=np.uint8)


@pytest.fixture
def decision_wsi():
    """Offline WSIData with 5 tiles whose intensities are 0, 32, 64, 96, 128."""
    wsi = WSIData(reader=_SyntheticReader())
    tiles = gpd.GeoDataFrame(
        {
            "tile_id": np.arange(5, dtype=np.int64),
            "geometry": [box(i * 32, 0, (i + 1) * 32, 32) for i in range(5)],
        }
    )
    add_shapes(wsi, "tiles", tiles)
    return wsi


class MockDecisionModel(DecisionModel):
    """Deterministic mock DecisionModel supporting Choice, YesNo, and Score."""

    def __init__(
        self,
        *,
        emit_logits: bool = False,
        device: str | None = None,
        extra_opt: str | None = None,
    ):
        self.model = torch.nn.Identity()
        self.emit_logits = emit_logits
        self.init_device = device
        self.extra_opt = extra_opt
        self.to_devices: list[Any] = []
        self.batch_sizes: list[int] = []
        self.seen_decide_kws: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "mock-decision"

    def to(self, device):
        self.to_devices.append(str(device))
        return super().to(device)

    def get_transform(self):
        from torchvision.transforms.v2 import Compose, ToDtype, ToImage

        return Compose([ToImage(), ToDtype(dtype=torch.float32, scale=True)])

    def decide(self, inputs, questions, **kwargs):
        named = self.validate_questions(questions)
        self.batch_sizes.append(len(inputs))
        self.seen_decide_kws.append(dict(kwargs))

        # Per-tile scalar intensity in [0, 1] from the image batch.
        if isinstance(inputs, torch.Tensor):
            means = inputs.detach().float().mean(dim=(1, 2, 3)).cpu().numpy()
        else:
            means = np.asarray([np.mean(im) for im in inputs], dtype=np.float32)

        out: dict[str, DecisionResult] = {}
        for q_name, q in named.items():
            choice_q = self.lower_to_choice(q)
            opts = tuple(choice_q.normalized_options(include_other=True).keys())
            k = len(opts)
            # Construct deterministic logits/probs that depend on tile intensity.
            # Higher intensity shifts probability mass toward later options.
            centers = np.linspace(0.0, 0.5, k, dtype=np.float32)
            logits = -10.0 * (means[:, None] - centers[None, :]) ** 2
            logits = logits.astype(np.float32)
            shifted = logits - logits.max(axis=-1, keepdims=True)
            exp = np.exp(shifted)
            probs = (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)
            out[q_name] = self.unpack_choice_probs(
                q,
                probs,
                opts,
                logits=logits if self.emit_logits else None,
            )
        return out


class TestPackagingConventions:
    """LazySlide must not re-export Choice, YesNo, or Score."""

    @pytest.mark.parametrize("symbol", ["Choice", "YesNo", "Score"])
    def test_primitives_not_reexported_from_lazyslide(self, symbol):
        assert not hasattr(zs, symbol)
        assert not hasattr(zs.tl, symbol)
        assert not hasattr(zs.tools, symbol)
        assert symbol not in zs.__all__
        assert symbol not in zs.tl.__all__

    def test_tile_decision_exported_from_tl(self):
        assert zs.tl.tile_decision is tile_decision
        assert "tile_decision" in zs.tl.__all__


class TestTileDecisionCore:
    def test_all_primitives_multibatch_and_storage(self, decision_wsi):
        model = MockDecisionModel(emit_logits=True)
        questions = {
            "tissue_type": Choice(
                "What tissue type is shown?",
                {
                    "tumor": "Invasive tumor",
                    "stroma": "Fibrous stroma",
                    "necrosis": "Necrosis",
                },
                allow_other=True,
            ),
            "has_mitosis": YesNo("Are mitotic figures present?"),
            "grade": Score(
                "Nuclear pleomorphism grade",
                {0: "none", 1: "mild", 2: "moderate", 3: "severe"},
            ),
        }

        ret = tile_decision(
            decision_wsi,
            model,
            questions,
            batch_size=2,
            device="cpu",
            pbar=False,
        )
        assert ret is None
        assert model.batch_sizes == [2, 2, 1]
        assert model.to_devices == ["cpu"]

        table_key = "mock-decision_tiles"
        assert table_key in decision_wsi.tables
        adata = decision_wsi.tables[table_key]
        assert adata.n_obs == 5

        # TableModel link columns
        assert list(adata.obs["tile_id"]) == [0, 1, 2, 3, 4]
        assert list(adata.obs["library_id"].unique()) == ["tiles"]

        # Choice: Categorical preserving all declared options including "other"
        assert isinstance(adata.obs["tissue_type"].dtype, pd.CategoricalDtype)
        assert list(adata.obs["tissue_type"].cat.categories) == [
            "tumor",
            "stroma",
            "necrosis",
            "other",
        ]
        # Tile 0 has intensity 0 -> closest to center 0.0 -> "tumor"
        assert adata.obs["tissue_type"].iloc[0] == "tumor"
        # Tile 4 has intensity 128/255 (~0.502) -> closest to center 0.5 -> "other"
        assert adata.obs["tissue_type"].iloc[4] == "other"

        # YesNo: boolean column
        assert adata.obs["has_mitosis"].dtype == np.dtype("bool")
        assert bool(adata.obs["has_mitosis"].iloc[0]) is True
        assert bool(adata.obs["has_mitosis"].iloc[4]) is False

        # Score: float32 expected score in [0, 3], monotonically increasing with intensity
        assert adata.obs["grade"].dtype == np.float32
        scores = adata.obs["grade"].to_numpy()
        assert np.all(np.diff(scores) > 0)

        # Confidence columns in obs
        for q_name in questions:
            conf = adata.obs[f"{q_name}_confidence"].to_numpy()
            assert conf.dtype == np.float32
            assert np.all((conf >= 0.0) & (conf <= 1.0))

        # Probs & logits DataFrames in obsm with option column labels
        probs_df = adata.obsm["tissue_type_probs"]
        assert isinstance(probs_df, pd.DataFrame)
        assert list(probs_df.columns) == ["tumor", "stroma", "necrosis", "other"]
        np.testing.assert_allclose(probs_df.to_numpy().sum(axis=1), 1.0, atol=1e-5)

        yesno_probs = adata.obsm["has_mitosis_probs"]
        assert isinstance(yesno_probs, pd.DataFrame)
        assert list(yesno_probs.columns) == ["yes", "no"]

        score_probs = adata.obsm["grade_probs"]
        assert isinstance(score_probs, pd.DataFrame)
        assert list(score_probs.columns) == ["0", "1", "2", "3"]
        np.testing.assert_allclose(
            score_probs.to_numpy() @ np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            scores,
            atol=1e-5,
        )

        logits_df = adata.obsm["tissue_type_logits"]
        assert isinstance(logits_df, pd.DataFrame)
        assert list(logits_df.columns) == ["tumor", "stroma", "necrosis", "other"]

        # JSON/HDF5-safe uns metadata
        assert adata.uns["model"] == "mock-decision"
        assert adata.uns["tile_key"] == "tiles"
        assert adata.uns["options"]["tissue_type"] == [
            "tumor",
            "stroma",
            "necrosis",
            "other",
        ]
        assert adata.uns["options"]["has_mitosis"] == ["yes", "no"]
        assert adata.uns["options"]["grade"] == ["0", "1", "2", "3"]
        for q_name, q in questions.items():
            assert adata.uns["questions"][q_name] == q.to_dict()
        # Verify the entire uns dictionary is JSON-serializable
        json.dumps(adata.uns)

    def test_single_question_and_sequence_questions(self, decision_wsi):
        model = MockDecisionModel()

        # Single unnamed Question -> key "q0"
        tile_decision(
            decision_wsi,
            model,
            YesNo("Contains tumor?"),
            key_added="single_unnamed",
            device="cpu",
            pbar=False,
        )
        assert "q0" in decision_wsi.tables["single_unnamed"].obs.columns

        # Sequence of named and unnamed Questions
        tile_decision(
            decision_wsi,
            model,
            [
                Choice("Tissue?", ["tumor", "normal"], name="tissue"),
                Score("Grade?", [0, 1, 2]),
            ],
            key_added="seq_questions",
            device="cpu",
            pbar=False,
        )
        obs_cols = decision_wsi.tables["seq_questions"].obs.columns
        assert "tissue" in obs_cols
        assert "q1" in obs_cols

    def test_registry_resolution_load_kws_and_decide_kws(
        self, decision_wsi, monkeypatch
    ):
        created: list[MockDecisionModel] = []

        class SpyRegisteredModel(MockDecisionModel):
            def __init__(self, device=None, extra_opt=None):
                super().__init__(device=device, extra_opt=extra_opt)
                created.append(self)

        monkeypatch.setitem(MODEL_REGISTRY, "mock-reg-decision", SpyRegisteredModel)

        tile_decision(
            decision_wsi,
            "mock-reg-decision",
            YesNo("Tumor?", name="tumor"),
            device="cpu",
            load_kws={"extra_opt": "custom"},
            decide_kws={"modality": "IHC"},
            pbar=False,
        )

        assert "mock-reg-decision_tiles" in decision_wsi.tables
        assert len(created) == 1
        assert created[0].init_device == "cpu"
        assert created[0].extra_opt == "custom"
        assert created[0].seen_decide_kws == [{"modality": "IHC"}]

    def test_registry_model_without_device_init_arg(self, decision_wsi, monkeypatch):
        class NoDeviceInitModel(MockDecisionModel):
            def __init__(self):
                super().__init__()

        monkeypatch.setitem(MODEL_REGISTRY, "no-dev-decision", NoDeviceInitModel)
        tile_decision(
            decision_wsi,
            "no-dev-decision",
            YesNo("Tumor?", name="tumor"),
            device="cpu",
            pbar=False,
        )
        assert "no-dev-decision_tiles" in decision_wsi.tables

    def test_storage_flags_and_continuous_score_without_probs(self, decision_wsi):
        model = MockDecisionModel(emit_logits=True)
        tile_decision(
            decision_wsi,
            model,
            Choice("Tissue?", ["a", "b"], name="t"),
            key_added="minimal",
            device="cpu",
            pbar=False,
            store_probs=False,
            store_confidence=False,
            store_logits=False,
        )
        adata = decision_wsi.tables["minimal"]
        assert "t" in adata.obs.columns
        assert "t_confidence" not in adata.obs.columns
        assert "t_probs" not in adata.obsm
        assert "t_logits" not in adata.obsm

        # Continuous score model returning probs=None, confidence=None, options=None
        class ContinuousScoreModel(DecisionModel):
            def __init__(self):
                self.model = torch.nn.Identity()

            def decide(self, inputs, questions, **kwargs):
                named = self.validate_questions(questions)
                n = len(inputs)
                return {
                    k: DecisionResult(
                        values=np.linspace(0.0, 1.0, n, dtype=np.float32),
                        probs=None,
                        confidence=None,
                        options=None,
                    )
                    for k in named
                }

        tile_decision(
            decision_wsi,
            ContinuousScoreModel(),
            Score("Severity", [0, 1, 2], name="sev"),
            key_added="continuous",
            device="cpu",
            pbar=False,
        )
        cont = decision_wsi.tables["continuous"]
        assert "sev" in cont.obs.columns
        assert "sev_confidence" not in cont.obs.columns
        assert "sev_probs" not in cont.obsm
        assert cont.uns["options"] == {}

    def test_duck_typed_decision_model_protocol(self, decision_wsi):
        """A duck-typed DecisionModelProtocol without validate_questions works."""

        class DuckDecisionModel:
            model = None
            name = "duck-decision"
            input_type: ClassVar[str] = "image"
            supported_primitives: ClassVar[frozenset[QuestionPrimitive]] = frozenset(
                {QuestionPrimitive.yes_no}
            )
            supports_multi_question: ClassVar[bool] = True

            def get_transform(self):
                return None

            def to(self, device):
                return self

            def try_compile(self, **compile_kws):
                pass

            def decide(self, inputs, questions, **kwargs):
                n = len(inputs)
                return {
                    k: DecisionResult.from_yes_no_probs(
                        np.full(n, 0.8, dtype=np.float32)
                    )
                    for k in questions
                }

        tile_decision(
            decision_wsi,
            DuckDecisionModel(),
            YesNo("Tumor?", name="tumor"),
            device="cpu",
            pbar=False,
        )
        adata = decision_wsi.tables["duck-decision_tiles"]
        assert bool(adata.obs["tumor"].all()) is True

    def test_custom_transform_and_tile_key(self, decision_wsi):
        custom_tiles = gpd.GeoDataFrame(
            {"geometry": [box(i * 32, 0, (i + 1) * 32, 32) for i in range(3)]}
        )
        add_shapes(decision_wsi, "custom_tiles", custom_tiles)

        seen_calls = []

        def custom_tf(img):
            seen_calls.append(img.shape)
            return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        tile_decision(
            decision_wsi,
            MockDecisionModel(),
            YesNo("Tumor?", name="tumor"),
            tile_key="custom_tiles",
            transform=custom_tf,
            device="cpu",
            pbar=False,
        )
        assert len(seen_calls) == 3
        adata = decision_wsi.tables["mock-decision_custom_tiles"]
        assert adata.n_obs == 3
        assert list(adata.obs["tile_id"]) == [0, 1, 2]


class TestTileDecisionErrors:
    def test_invalid_batch_size(self, decision_wsi):
        with pytest.raises(ValueError, match="batch_size"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                YesNo("Tumor?"),
                batch_size=0,
                device="cpu",
                pbar=False,
            )

    def test_unknown_registry_model(self, decision_wsi):
        with pytest.raises(KeyError):
            tile_decision(
                decision_wsi,
                "nonexistent-decision-model",
                YesNo("Tumor?"),
                device="cpu",
                pbar=False,
            )

    def test_non_protocol_model_raises_type_error(self, decision_wsi):
        with pytest.raises(TypeError, match="DecisionModelProtocol"):
            tile_decision(
                decision_wsi,
                object(),
                YesNo("Tumor?"),
                device="cpu",
                pbar=False,
            )

    def test_non_image_input_type_rejected(self, decision_wsi):
        class SlideDecisionModel(MockDecisionModel):
            input_type = "slide_embedding"

        with pytest.raises(ValueError, match="input_type='image'"):
            tile_decision(
                decision_wsi,
                SlideDecisionModel(),
                YesNo("Tumor?"),
                device="cpu",
                pbar=False,
            )

    def test_unsupported_primitive_raises(self, decision_wsi):
        class ChoiceOnlyModel(MockDecisionModel):
            supported_primitives = frozenset({QuestionPrimitive.choice})

        with pytest.raises(NotImplementedError):
            tile_decision(
                decision_wsi,
                ChoiceOnlyModel(),
                YesNo("Tumor?"),
                device="cpu",
                pbar=False,
            )

    @pytest.mark.parametrize("bad_name", ["tile_id", "library_id"])
    def test_reserved_question_name_rejected(self, decision_wsi, bad_name):
        with pytest.raises(ValueError, match="reserved"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                YesNo("Tumor?", name=bad_name),
                device="cpu",
                pbar=False,
            )

    def test_confidence_column_collision_rejected(self, decision_wsi):
        with pytest.raises(ValueError, match="collides"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                {
                    "tumor": YesNo("Tumor?"),
                    "tumor_confidence": YesNo("High confidence?"),
                },
                device="cpu",
                pbar=False,
            )

    def test_empty_tiles_raises(self, decision_wsi, monkeypatch):
        monkeypatch.setattr(
            decision_wsi.ds, "tile_images", lambda tile_key, transform=None: []
        )
        with pytest.raises(ValueError, match="empty tile table"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                YesNo("Tumor?"),
                tile_key="tiles",
                device="cpu",
                pbar=False,
            )

    @pytest.mark.parametrize(
        ("bad_output", "exc", "match"),
        [
            ([1, 2], TypeError, "mapping"),
            (
                {"wrong_key": DecisionResult.from_yes_no_probs([0.5, 0.5])},
                ValueError,
                "unexpected question keys",
            ),
            ({"q0": "not_a_result"}, TypeError, "DecisionResult"),
            (
                {"q0": DecisionResult.from_yes_no_probs([0.5])},
                ValueError,
                "has 1 rows for a batch of 2",
            ),
        ],
    )
    def test_invalid_model_output_raises(self, decision_wsi, bad_output, exc, match):
        class BadOutputModel(MockDecisionModel):
            def decide(self, inputs, questions, **kwargs):
                return bad_output

        with pytest.raises(exc, match=match):
            tile_decision(
                decision_wsi,
                BadOutputModel(),
                YesNo("Tumor?"),
                batch_size=2,
                device="cpu",
                pbar=False,
            )


class TestPathJevPCompatibility:
    """Verify PathJevP registry entry and interface align with tile_decision."""

    def test_pathjev_p_registered_and_compatible(self):
        from lazyslide_models import DecisionModelProtocol, list_models
        from lazyslide_models.decision import PathJevP

        assert "pathjev-p" in list_models(task="decision")
        assert MODEL_REGISTRY["pathjev-p"] is PathJevP
        assert PathJevP.input_type == "image"
        assert {
            QuestionPrimitive.choice,
            QuestionPrimitive.yes_no,
            QuestionPrimitive.score,
        }.issubset(PathJevP.supported_primitives)
        # Verify an uninitialized shell satisfies DecisionModelProtocol
        shell = object.__new__(PathJevP)
        assert isinstance(shell, DecisionModelProtocol)
        assert shell.get_transform() is not None
