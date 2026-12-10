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


def test_compare_manifests():
    from neuralcore.experiments import compare_manifests

    a = run_manifest(7, {"lr": 0.1}, [2, 1])
    b = run_manifest(7, {"lr": 0.2}, [2, 1.5])
    report = compare_manifests(a, b, 0.5)
    assert report["passed"] and report["changed_parameters"] == ["lr"]
    assert report["baseline_sha256"] == a["sha256"]
    assert not compare_manifests(a, b, 0.25)["passed"]
    with pytest.raises(ValueError):
        compare_manifests(a, run_manifest(8, {}, [2, 1]))
    with pytest.raises(ValueError):
        compare_manifests(a, b, True)


def test_comparison_evidence():
    from neuralcore.experiments import comparison_evidence, verify_comparison_evidence

    baseline = run_manifest(7, {"lr": 0.1}, [2, 1])
    candidate = run_manifest(7, {"lr": 0.2}, [2, 1.5])
    evidence = comparison_evidence(baseline, candidate, "a" * 64, 0.25)
    digest = evidence["evidence_sha256"]
    assert not evidence["passed"]
    assert verify_comparison_evidence(evidence, digest)
    assert comparison_evidence(baseline, candidate, "b" * 64, 0.25)["evidence_sha256"] != digest
    evidence["passed"] = True
    assert not verify_comparison_evidence(evidence, digest)
    with pytest.raises(ValueError):
        comparison_evidence(baseline, candidate, "not-a-digest")
