import numpy as np

from orderpulse.models.calibration import TemperatureScaler, ece, sigmoid


def _data(scale: float, n: int = 40000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    g = rng.normal(0, 2, n)
    y = (rng.random(n) < sigmoid(g)).astype(int)
    return g * scale, y


def test_ece_is_small_for_calibrated_scores() -> None:
    z, y = _data(scale=1.0)
    assert ece(y, sigmoid(z)) < 0.02


def test_temperature_recovers_overconfidence() -> None:
    z, y = _data(scale=3.0)  # model logits are 3x too extreme
    scaler = TemperatureScaler().fit(z, y)
    assert 2.5 < scaler.T < 3.5
    assert ece(y, scaler.transform(z)) < ece(y, sigmoid(z))