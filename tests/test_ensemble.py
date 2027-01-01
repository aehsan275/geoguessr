import numpy as np
import pytest

from instinct.ensemble import blend_ensemble_probs
from instinct.model import InstinctConfig


def test_instinct_config_image_size_default_and_override():
    cfg_default = InstinctConfig.from_dict({"num_geocells": 12000})
    assert cfg_default.image_size == 384
    cfg_512 = InstinctConfig.from_dict({"image_size": 512, "num_geocells": 12000})
    assert cfg_512.image_size == 512


def test_blend_ensemble_probs_weights_and_validation():
    la = np.array([[4.0, 0.0, 0.0]], dtype=np.float64)
    lb = np.array([[0.0, 4.0, 0.0]], dtype=np.float64)
    oa = np.array([[1.0, -1.0]], dtype=np.float64)
    ob = np.array([[-1.0, 1.0]], dtype=np.float64)

    pa, oa_out = blend_ensemble_probs(la, oa, lb, ob, weight_b=0.0, temp_a=1.0, temp_b=1.0)
    assert pa[0, 0] > 0.95
    np.testing.assert_allclose(oa_out, oa)

    pb, ob_out = blend_ensemble_probs(la, oa, lb, ob, weight_b=1.0, temp_a=1.0, temp_b=1.0)
    assert pb[0, 1] > 0.95
    np.testing.assert_allclose(ob_out, ob)

    pm, om_out = blend_ensemble_probs(la, oa, lb, ob, weight_b=0.5, temp_a=1.0, temp_b=1.0)
    assert pm[0].sum() == pytest.approx(1.0)
    assert pm[0, 0] == pytest.approx(pm[0, 1])
    np.testing.assert_allclose(om_out, np.zeros_like(oa))

    with pytest.raises(ValueError, match="weight_b"):
        blend_ensemble_probs(la, oa, lb, ob, weight_b=1.5)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        blend_ensemble_probs(la, oa, lb[:, :2], ob, weight_b=0.5)
