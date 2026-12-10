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


def test_manifest_file_roundtrip_and_tamper(tmp_path):
    from neuralcore.experiments import load_manifest, save_manifest

    manifest = run_manifest(7, {"epochs": 2}, [1.0, 0.2])
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    assert load_manifest(path) == manifest
    original = path.read_bytes()
    manifest["losses"][0] = 10.0
    with pytest.raises(ValueError, match="fingerprint"):
        save_manifest(manifest, path)
    assert path.read_bytes() == original
    path.write_bytes(original.replace(b"1.0", b"9.0"))
    with pytest.raises(ValueError, match="fingerprint"):
        load_manifest(path)
    path.write_text('{"version":1,"version":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(path)
