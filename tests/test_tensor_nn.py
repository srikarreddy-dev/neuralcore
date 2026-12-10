import numpy as np
import pytest
from neuralcore.tensor import Tensor
from neuralcore.tensor_nn import MLP, Adam, cross_entropy
from neuralcore.tensor_demo import train
from neuralcore.weights import save_weights, load_weights


def test_stable_loss_and_gradients():
    x = Tensor([[1000, 1001], [0, -1]])
    loss = cross_entropy(x, [1, 0])
    loss.backward()
    assert np.isfinite(loss.data)
    np.testing.assert_allclose(x.grad.sum(axis=1), 0, atol=1e-12)
    for i in range(2):
        for j in range(2):
            a = x.data.copy()
            b = a.copy()
            a[i, j] += 1e-4
            b[i, j] -= 1e-4
            expected = (cross_entropy(a, [1, 0]).data - cross_entropy(b, [1, 0]).data) / 2e-4
            assert x.grad[i, j] == pytest.approx(expected, abs=1e-8)


def test_training_and_weight_roundtrip(tmp_path):
    model, report = train()
    assert report["accuracy"] == 1
    assert report["final_loss"] < .05
    path = tmp_path / "weights.json"
    save_weights(model, path)
    restored = MLP([2, 8, 2], seed=5)
    load_weights(restored, path)
    np.testing.assert_array_equal(model([[1, 0]]).data, restored([[1, 0]]).data)
    before = restored([[1, 0]]).data.copy()
    path.write_text('{"version":1,"parameters":[[1]]}')
    with pytest.raises(ValueError):
        load_weights(restored, path)
    np.testing.assert_array_equal(before, restored([[1, 0]]).data)


def test_bad_gradient_is_atomic():
    model = MLP([2, 2])
    opt = Adam(model)
    params = model.parameters()
    params[0].grad[:] = np.nan
    with pytest.raises(ValueError):
        opt.step()
    assert opt.t == 0 and model.parameters()[0] is params[0]


def test_weight_loader_rejects_nonstandard_and_duplicate_json(tmp_path):
    model = MLP([2, 2])
    before = [p.data.copy() for p in model.parameters()]
    path = tmp_path / "bad.json"
    for payload in (
        '{"version":1,"parameters":[NaN]}',
        '{"version":1,"version":1,"parameters":[]}',
    ):
        path.write_text(payload)
        with pytest.raises(ValueError):
            load_weights(model, path)
        for expected, actual in zip(before, model.parameters()):
            np.testing.assert_array_equal(expected, actual.data)
