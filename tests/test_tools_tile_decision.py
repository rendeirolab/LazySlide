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
            "tissue_id": np.array([0, 0, 0, 1, 1], dtype=np.int64),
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
    ):
        self.model = torch.nn.Identity()
        self.emit_logits = emit_logits
        self.init_device = device
        self.to_devices: list[Any] = []
        self.batch_sizes: list[int] = []
        self.seen_model_kwargs: list[dict[str, Any]] = []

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
        self.seen_model_kwargs.append(dict(kwargs))

        if isinstance(inputs, torch.Tensor):
            means = inputs.detach().float().mean(dim=(1, 2, 3)).cpu().numpy()
        else:
            means = np.asarray([np.mean(im) for im in inputs], dtype=np.float32)

        out: dict[str, DecisionResult] = {}
        for q_name, q in named.items():
            choice_q = self.lower_to_choice(q)
            opts = tuple(choice_q.normalized_options(include_other=True).keys())
            k = len(opts)
            centers = np.linspace(0.0, 0.5, k, dtype=np.float32)
            logits = (-10.0 * (means[:, None] - centers[None, :]) ** 2).astype(
                np.float32
            )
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


class TestProgressiveAPI:
    def test_level1_choice_shorthand(self, decision_wsi):
        model = MockDecisionModel()
        ret = tile_decision(
            decision_wsi,
            model,
            question="Which Gleason pattern predominates?",
            options=["benign", "gp3", "gp4", "gp5"],
            key_added="gleason",
            batch_size=2,
            device="cpu",
            pbar=False,
        )
        assert ret is None
        assert model.batch_sizes == [2, 2, 1]

        # Summary columns on wsi["tiles"]
        tiles = decision_wsi["tiles"]
        assert "gleason_label" in tiles.columns
        assert "gleason_prob" in tiles.columns
        assert isinstance(tiles["gleason_label"].dtype, pd.CategoricalDtype)
        assert list(tiles["gleason_label"].cat.categories) == [
            "benign",
            "gp3",
            "gp4",
            "gp5",
        ]
        assert tiles["gleason_label"].iloc[0] == "benign"
        assert tiles["gleason_label"].iloc[4] == "gp5"
        assert tiles["gleason_prob"].dtype == np.float32

        # Full probability table in wsi.tables["gleason"]
        assert "gleason" in decision_wsi.tables
        adata = decision_wsi.tables["gleason"]
        assert adata.shape == (5, 4)
        assert list(adata.var_names) == [
            "gleason:benign",
            "gleason:gp3",
            "gleason:gp4",
            "gleason:gp5",
        ]
        assert list(adata.var["question"]) == ["gleason"] * 4
        assert list(adata.var["option"]) == ["benign", "gp3", "gp4", "gp5"]
        assert list(adata.var["primitive"]) == ["choice"] * 4
        np.testing.assert_allclose(adata.X.sum(axis=1), 1.0, atol=1e-5)
        assert list(adata.obs["tile_id"]) == [0, 1, 2, 3, 4]
        assert list(adata.obs["tissue_id"]) == [0, 0, 0, 1, 1]

    def test_level1_yes_no_shorthand(self, decision_wsi):
        model = MockDecisionModel()
        tile_decision(
            decision_wsi,
            model,
            question="Is tumor necrosis present in this tile?",
            key_added="necrosis",
            device="cpu",
            pbar=False,
        )
        # Summary column on wsi["tiles"] is P(yes) directly
        tiles = decision_wsi["tiles"]
        assert "necrosis" in tiles.columns
        assert tiles["necrosis"].dtype == np.float32

        adata = decision_wsi.tables["necrosis"]
        assert list(adata.var_names) == ["necrosis:yes", "necrosis:no"]
        assert list(adata.var["primitive"]) == ["yes_no", "yes_no"]
        np.testing.assert_allclose(
            tiles["necrosis"].to_numpy(), adata.X[:, 0], atol=1e-6
        )

    def test_level2_rich_descriptions_and_allow_other(self, decision_wsi):
        model = MockDecisionModel()
        tile_decision(
            decision_wsi,
            model,
            question="Which Gleason pattern predominates?",
            options={
                "benign": "benign (non-cancerous) prostate tissue",
                "gp3": "Gleason pattern 3 carcinoma",
                "gp4": "Gleason pattern 4 carcinoma",
            },
            allow_other=True,
            key_added="gleason",
            device="cpu",
            pbar=False,
        )
        tiles = decision_wsi["tiles"]
        assert list(tiles["gleason_label"].cat.categories) == [
            "benign",
            "gp3",
            "gp4",
            "other",
        ]
        adata = decision_wsi.tables["gleason"]
        assert list(adata.var_names) == [
            "gleason:benign",
            "gleason:gp3",
            "gleason:gp4",
            "gleason:other",
        ]
        q_meta = adata.uns["decisions"]["questions"]["gleason"]
        assert q_meta["allow_other"] is True
        assert q_meta["options"]["gp3"] == "Gleason pattern 3 carcinoma"
        json.dumps(adata.uns)

    def test_level3_multi_question_panel_and_logits(self, decision_wsi):
        model = MockDecisionModel(emit_logits=True)
        questions = {
            "tissue": Choice(
                "What tissue type is shown?",
                ["tumor", "stroma", "normal"],
                allow_other=True,
            ),
            "necrosis": YesNo("Is necrosis present?"),
            "til_grade": Score(
                "Rate lymphocytic infiltration.",
                {0: "none", 1: "mild", 2: "moderate", 3: "dense"},
            ),
        }

        tile_decision(
            decision_wsi,
            model,
            questions=questions,
            key_added="pathjev_panel",
            batch_size=2,
            device="cpu",
            pbar=False,
        )
        assert model.batch_sizes == [2, 2, 1]

        # Summary columns on wsi["tiles"]
        tiles = decision_wsi["tiles"]
        assert "tissue_label" in tiles.columns
        assert "tissue_prob" in tiles.columns
        assert "necrosis" in tiles.columns
        assert "til_grade" in tiles.columns
        scores = tiles["til_grade"].to_numpy()
        assert scores.dtype == np.float32
        assert np.all(np.diff(scores) > 0)

        # Full probability table
        adata = decision_wsi.tables["pathjev_panel"]
        # 4 (tissue + other) + 2 (yes/no) + 4 (score 0..3) = 10 columns
        assert adata.shape == (5, 10)
        assert list(adata.var_names) == [
            "tissue:tumor",
            "tissue:stroma",
            "tissue:normal",
            "tissue:other",
            "necrosis:yes",
            "necrosis:no",
            "til_grade:0",
            "til_grade:1",
            "til_grade:2",
            "til_grade:3",
        ]
        # Verify til_grade expected value matches probs @ scale_values
        til_probs = adata[:, adata.var["question"] == "til_grade"].X
        np.testing.assert_allclose(
            til_probs @ np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            scores,
            atol=1e-5,
        )
        # Logits stored automatically in obsm when returned by model
        assert isinstance(adata.obsm["tissue_logits"], pd.DataFrame)
        assert list(adata.obsm["tissue_logits"].columns) == [
            "tumor",
            "stroma",
            "normal",
            "other",
        ]
        # Provenance in uns["decisions"] is JSON-serializable
        assert adata.uns["decisions"]["model"] == "mock-decision"
        assert adata.uns["decisions"]["tile_key"] == "tiles"
        for q_name, q in questions.items():
            assert adata.uns["decisions"]["questions"][q_name] == q.to_dict()
        json.dumps(adata.uns)

    def test_level4_cascaded_tile_mask(self, decision_wsi):
        # Stage 1: classify tissue
        tile_decision(
            decision_wsi,
            MockDecisionModel(),
            question="Tissue type?",
            options=["tumor", "stroma"],
            key_added="tissue",
            device="cpu",
            pbar=False,
        )
        mask = decision_wsi["tiles"]["tissue_label"] == "tumor"
        n_selected = int(mask.sum())
        assert 0 < n_selected < 5

        # Stage 2: only grade tiles predicted as tumor
        stage2_model = MockDecisionModel(emit_logits=True)
        tile_decision(
            decision_wsi,
            stage2_model,
            questions={
                "gleason": Choice("Gleason?", ["gp3", "gp4", "gp5"]),
                "mitosis": YesNo("Mitosis?"),
                "grade": Score("Grade?", [0, 1, 2]),
            },
            tile_mask=mask,
            key_added="tumor_grading",
            batch_size=2,
            device="cpu",
            pbar=False,
        )
        # Only selected tiles were evaluated
        assert sum(stage2_model.batch_sizes) == n_selected

        tiles = decision_wsi["tiles"]
        skipped = ~mask.to_numpy()
        active = mask.to_numpy()

        # Active tiles have valid values; skipped tiles have NaN / missing
        assert tiles["gleason_label"].iloc[active].notna().all()
        assert tiles["gleason_label"].iloc[skipped].isna().all()
        assert np.all(np.isfinite(tiles["gleason_prob"].to_numpy()[active]))
        assert np.all(np.isnan(tiles["gleason_prob"].to_numpy()[skipped]))
        assert np.all(np.isfinite(tiles["mitosis"].to_numpy()[active]))
        assert np.all(np.isnan(tiles["mitosis"].to_numpy()[skipped]))
        assert np.all(np.isfinite(tiles["grade"].to_numpy()[active]))
        assert np.all(np.isnan(tiles["grade"].to_numpy()[skipped]))

        adata = decision_wsi.tables["tumor_grading"]
        assert adata.n_obs == 5
        assert np.all(np.isfinite(adata.X[active]))
        assert np.all(np.isnan(adata.X[skipped]))
        assert np.all(np.isnan(adata.obsm["gleason_logits"].to_numpy()[skipped]))

    def test_all_false_tile_mask_skips_inference(self, decision_wsi):
        model = MockDecisionModel()
        tile_decision(
            decision_wsi,
            model,
            question="Tissue?",
            options=["a", "b"],
            tile_mask=[False] * 5,
            key_added="masked_out",
            device="cpu",
            pbar=False,
        )
        assert model.batch_sizes == []
        tiles = decision_wsi["tiles"]
        assert tiles["masked_out_label"].isna().all()
        assert np.all(np.isnan(tiles["masked_out_prob"].to_numpy()))
        adata = decision_wsi.tables["masked_out"]
        assert adata.shape == (5, 2)
        assert np.all(np.isnan(adata.X))


class TestTileDecisionFeatures:
    def test_default_table_key_and_question_object(self, decision_wsi):
        model = MockDecisionModel()
        tile_decision(
            decision_wsi,
            model,
            question=Score("Grade?", [0, 1, 2], name="grade"),
            device="cpu",
            pbar=False,
        )
        assert "mock-decision_tiles_decisions" in decision_wsi.tables
        assert "grade" in decision_wsi["tiles"].columns

    def test_sequence_questions(self, decision_wsi):
        model = MockDecisionModel()
        tile_decision(
            decision_wsi,
            model,
            questions=[
                Choice("Tissue?", ["tumor", "normal"], name="tissue"),
                YesNo("Necrosis?"),
            ],
            device="cpu",
            pbar=False,
        )
        tiles = decision_wsi["tiles"]
        assert "tissue_label" in tiles.columns
        assert "tissue_prob" in tiles.columns
        assert "q1" in tiles.columns

    def test_registry_resolution_and_model_kwargs(self, decision_wsi, monkeypatch):
        created: list[MockDecisionModel] = []

        class SpyRegisteredModel(MockDecisionModel):
            def __init__(self, device=None):
                super().__init__(device=device)
                created.append(self)

        monkeypatch.setitem(MODEL_REGISTRY, "mock-reg-decision", SpyRegisteredModel)

        tile_decision(
            decision_wsi,
            "mock-reg-decision",
            question="Tumor?",
            key_added="tumor",
            device="cpu",
            pbar=False,
            modality="IHC",
        )
        assert "tumor" in decision_wsi.tables
        assert len(created) == 1
        assert created[0].init_device == "cpu"
        assert created[0].seen_model_kwargs == [{"modality": "IHC"}]

    def test_continuous_score_model_without_probs(self, decision_wsi):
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
            question=Score("Severity", [0, 1, 2], name="sev"),
            key_added="continuous",
            device="cpu",
            pbar=False,
        )
        assert "sev" in decision_wsi["tiles"].columns
        adata = decision_wsi.tables["continuous"]
        assert adata.shape == (5, 0)

    def test_duck_typed_decision_model_protocol(self, decision_wsi):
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
            question="Tumor?",
            key_added="tumor",
            device="cpu",
            pbar=False,
        )
        np.testing.assert_allclose(
            decision_wsi["tiles"]["tumor"].to_numpy(), 0.8, atol=1e-6
        )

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
            question="Tumor?",
            tile_key="custom_tiles",
            transform=custom_tf,
            key_added="tumor",
            device="cpu",
            pbar=False,
        )
        assert len(seen_calls) == 3
        assert len(decision_wsi["custom_tiles"]["tumor"]) == 3
        assert decision_wsi.tables["tumor"].n_obs == 3


class TestTileDecisionErrors:
    def test_missing_or_both_question_args(self, decision_wsi):
        with pytest.raises(ValueError, match="either `question` or `questions`"):
            tile_decision(decision_wsi, MockDecisionModel(), device="cpu", pbar=False)

        with pytest.raises(ValueError, match="not both"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                question="Tumor?",
                questions=[YesNo("Necrosis?")],
                device="cpu",
                pbar=False,
            )

    def test_options_or_allow_other_misuse(self, decision_wsi):
        with pytest.raises(ValueError, match="only be used with `question`"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                questions=[YesNo("Tumor?")],
                options=["a", "b"],
                device="cpu",
                pbar=False,
            )

        with pytest.raises(ValueError, match="`allow_other=True` requires `options`"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                question="Tumor?",
                allow_other=True,
                device="cpu",
                pbar=False,
            )

        with pytest.raises(ValueError, match="cannot be combined"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                question=YesNo("Tumor?"),
                options=["yes", "no"],
                device="cpu",
                pbar=False,
            )

    def test_invalid_tile_mask_length(self, decision_wsi):
        with pytest.raises(ValueError, match="tile_mask"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                question="Tumor?",
                tile_mask=[True, False],
                device="cpu",
                pbar=False,
            )

    def test_invalid_batch_size(self, decision_wsi):
        with pytest.raises(ValueError, match="batch_size"):
            tile_decision(
                decision_wsi,
                MockDecisionModel(),
                question="Tumor?",
                batch_size=0,
                device="cpu",
                pbar=False,
            )

    def test_unknown_registry_model(self, decision_wsi):
        with pytest.raises(KeyError):
            tile_decision(
                decision_wsi,
                "nonexistent-decision-model",
                question="Tumor?",
                device="cpu",
                pbar=False,
            )

    def test_non_protocol_model_raises_type_error(self, decision_wsi):
        with pytest.raises(TypeError, match="DecisionModelProtocol"):
            tile_decision(
                decision_wsi,
                object(),
                question="Tumor?",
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
                question="Tumor?",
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
                question="Tumor?",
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
                question="Tumor?",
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
                question="Tumor?",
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
        shell = object.__new__(PathJevP)
        assert isinstance(shell, DecisionModelProtocol)
        assert shell.get_transform() is not None
