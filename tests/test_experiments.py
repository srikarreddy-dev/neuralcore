import pytest

from neuralcore.experiments import run_manifest


def test_deterministic_and_isolated():
    params = {"lr": 0.1, "epochs": 2}
    losses = [1.0, 0.2]
    first = run_manifest(7, params, losses)
    assert first == run_manifest(7, dict(reversed(list(params.items()))), losses)
    losses.append(0.1)
    assert first["losses"] == [1.0, 0.2]
    assert first["sha256"] != run_manifest(7, params, losses)["sha256"]


@pytest.mark.parametrize("losses", [[], [float("nan")], [-1], [True]])
def test_bad_losses(losses):
    with pytest.raises(ValueError):
        run_manifest(1, {}, losses)
