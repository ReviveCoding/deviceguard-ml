from pathlib import Path

import numpy as np
import pytest
import torch

from deviceguard.config import Paths
from deviceguard.v2_models import (
    AdvancedAdapter,
    AdvancedConfig,
    TabRConfig,
    _make_model,
    _make_tabr_model,
)


def test_tabm_and_tabm_mini_adapter_serialization(tmp_path: Path) -> None:
    for kind in ("tabm", "tabm-mini"):
        config = AdvancedConfig(kind=kind, feature_count=4, ensemble_members=8, d_block=16)
        model = _make_model(config)
        adapter = AdvancedAdapter(
            kind,
            config,
            model,
            np.zeros(4, dtype=np.float32),
            np.ones(4, dtype=np.float32),
            1.0,
            0,
            0.5,
        )
        target = tmp_path / f"{kind}.pt"
        adapter.save(target)
        restored = AdvancedAdapter.load(target)
        values = np.ones((3, 4), dtype=np.float32)
        np.testing.assert_allclose(adapter.score(values), restored.score(values), atol=1e-7)


def test_ft_transformer_adapter_shape() -> None:
    config = AdvancedConfig(kind="ft-transformer", feature_count=5, d_block=16)
    model = _make_model(config)
    assert model(torch.ones(4, 5), None).shape == (4, 1)


def test_optional_official_tabr_adapter_shape() -> None:
    checkout = Paths.from_environment().runtime / "downloads/tabular-dl-tabr"
    if not checkout.is_dir():
        pytest.skip("Pinned optional TabR checkout is not installed")
    config = TabRConfig(feature_count=4, checkout=str(checkout), revision="test", d_main=8)
    model = _make_tabr_model(config)
    logits = model(
        x_={"num": torch.ones(2, 4)},
        y=None,
        candidate_x_={"num": torch.arange(24, dtype=torch.float32).reshape(6, 4)},
        candidate_y=torch.tensor([0, 1, 0, 1, 0, 1]),
        context_size=2,
        is_train=False,
    )
    assert logits.shape == (2, 1)
