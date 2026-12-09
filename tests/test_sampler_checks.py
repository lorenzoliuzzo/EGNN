import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks import sampler_checks  # noqa: E402
from src.measure import exact_plaquette_2d  # noqa: E402


@pytest.fixture
def short_chains(monkeypatch):
    monkeypatch.setattr(sampler_checks, "SHAPE", (4, 4))
    monkeypatch.setattr(sampler_checks, "WARMUP", 150)
    monkeypatch.setattr(sampler_checks, "N_TRAJ", 400)


def test_correct_chain_matches_the_exact_plaquette(short_chains):
    row = sampler_checks.chain(2.0, seed=0, loops=True)
    m, e = row["plaquette"]
    assert abs(m - exact_plaquette_2d(2.0, 3)) < 4 * e
    assert 0.5 < row["acceptance"] < 1.0
    assert abs(row["exp_minus_dh"][0] - 1) < 4 * row["exp_minus_dh"][1] + 0.02


def test_no_metropolis_chain_accepts_everything(short_chains):
    row = sampler_checks.chain(2.0, seed=0, eps_scale=2.0, metropolis=False)
    assert row["acceptance"] == 1.0
