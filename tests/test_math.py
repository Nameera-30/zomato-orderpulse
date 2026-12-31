import numpy as np
from pytest import approx

from orderpulse.features.geo import haversine_km
from orderpulse.rag.similarity import cosine, dot, l2_norm


def test_haversine_one_degree_of_latitude() -> None:
    assert float(haversine_km(0, 0, 1, 0)) == approx(111.195, abs=0.01)


def test_haversine_same_point_is_zero() -> None:
    assert float(haversine_km(12.97, 77.59, 12.97, 77.59)) == approx(0.0, abs=1e-9)


def test_haversine_bengaluru_chennai() -> None:
    assert float(haversine_km(12.9716, 77.5946, 13.0827, 80.2707)) == approx(290.2, abs=1.5)


def test_cosine_reference_value() -> None:
    a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])
    assert cosine(a, b) == approx(0.974632, abs=1e-5)


def test_normalised_dot_equals_cosine() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=8), rng.normal(size=8)
    assert dot(a / l2_norm(a), b / l2_norm(b)) == approx(cosine(a, b))