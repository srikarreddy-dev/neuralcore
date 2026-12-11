# NeuralCore — product guide and edition specification

**Public engineering preview; no paid edition is available.** Product focus: Local training experiments and reproducibility. Community and the merged preview are implemented; other tier descriptions are proposed requirements.

## Setup and first workflow

Python 3.11+ and NumPy. Run `python -m pip install -e ".[dev]"`, `python -m pytest -q`, then `python -m neuralcore.tensor_demo`.

Use `from neuralcore.experiments import run_manifest; print(run_manifest(7, {"lr": 0.1, "epochs": 2}, [1.0, 0.2]))`. The manifest records a seed, bounded hyperparameters and finite nonnegative loss history; the SHA-256 is deterministic for the same canonical payload. It does not guarantee hardware-independent model training or authenticate the manifest.

## Verification and troubleshooting

- Run the README verification commands on the checked-out revision.
- [Post-merge CI evidence](https://github.com/srikarreddy-dev/neuralcore/actions/runs/48640293289) is historical, not a warranty.
- Reproduce with synthetic inputs. Record commit, environment, configuration and sanitized errors in bug reports. Do not upload secrets or confidential data.
- If a report is incomplete or fails, investigate rather than assuming a safe or correct result.

## Edition specification

| Edition | Scope | Release requirement |
|---|---|---|
| Community | Existing documented core | Available; version and limitations in README |
| Pro | Training run manifests and atomic JSON storage; experiment comparison and explicit dataset/environment metadata | Preview available; remaining features require documented API, positive and negative tests, clean-install verification and versioned outputs |
| Team | Shared experiment registry, controlled project access and reproducible baseline reviews | Planned; demonstrate scope isolation, authorized collaboration, configuration history and conflict handling |
| Enterprise | Access-controlled artifact storage, retention, provenance verification and independent security review | Planned; threat model, least privilege, recovery/retention tests, independent review and support terms |
| Commercial/OEM | Support, integration and separately negotiated add-ons | Not offered; ownership, dependency and written agreement review required |

## Security and operational boundaries

Educational CPU NumPy framework, not GPU/distributed training or production inference. Trusted-local artifacts only. No service-level agreement, hosted service or compliance certification is promised. Use only supported, trusted inputs.

## Licensing and distribution

Existing MIT grants remain unchanged. Publicly released preview code is not proprietary or paywalled. Future paid offerings may provide support, managed services or separately developed add-ons only after rights and dependency review. This guide sets no commercial terms, pricing, or entitlement service.

## Release checklist

- [ ] Complete remaining Pro functionality with end-to-end tests.
- [ ] Complete Team and Enterprise isolation, governance and audit controls.
- [ ] Confirm ownership and notices; obtain approval of commercial terms.
- [ ] Publish versioned artifacts, user/administrator guides and upgrade/rollback notes.
- [ ] Independently review and document support/security contact arrangements.

## Manifest storage preview

Call `save_manifest(manifest, path)` and `load_manifest(path)` from `neuralcore.experiments`. Storage is bounded to 4 MiB, validates schema and recomputes the fingerprint, rejects duplicate keys and replaces a target atomically after validation. It is plain JSON, not executable model serialization. SHA-256 detects inconsistent content, not deliberate tampering by someone able to recompute the digest. Use trusted local paths.

## Reviewed baseline workflow (local collaboration preview)

Use `compare_manifests(baseline, candidate, max_final_loss_increase=0.5)` from `neuralcore.experiments`. Both manifests are revalidated, seeds and history lengths must match, and the report records baseline/candidate digests, changed parameter names and final loss delta. Keep reviewed baselines in version control. Dataset equivalence is the caller's responsibility; no hosted experiment registry is implemented.

## Audit evidence preview

Call `comparison_evidence(baseline, candidate, dataset_sha256, max_final_loss_increase)` and verify via `verify_comparison_evidence(evidence, expected_sha256)`. Binds validated manifest digests, caller-supplied dataset digest, threshold and result. The library does not read the dataset or establish that training actually used it. Retain an independent evidence digest; no signed lineage or hosted registry.

## Release source inventory

Run `python3 tools/release_inventory.py > /tmp/source-inventory.json` from a clean repository root and `python3 tools/release_inventory.py --verify /tmp/source-inventory.json` against the same revision. CI tests the inventory tool and archives a bounded, deterministic manifest of tracked regular files, Git blob IDs and SHA-256 hashes of checkout bytes. Dirty tracked files and unsupported file types fail closed; untracked files are intentionally excluded. This requires a trusted checkout with no concurrent writer, and line-ending conversion can change hashes. It is a source inventory, not a dependency SBOM, signed provenance, reproducible binary build or security certification. Retain the manifest independently.

## Package verification

CI builds the source distribution and wheel, checks distribution metadata with Twine, installs the wheel in a fresh virtual environment outside the source tree, runs pip check and imports the installed module. It archives the packages and SHA-256 checksums as CI artifacts. This is package validation, not publication to a package registry, independent reproducibility or stable release approval. The current release-candidate version is unchanged.
