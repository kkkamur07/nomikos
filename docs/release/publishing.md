# Publishing nomikos-inference to PyPI

`nomikos-inference` (the `nomikos_inference/` package, console script `nomikos`)
has never been published. On 2026-12-02 the name was free on PyPI, there were no
`v*` tags or GitHub releases, and the repository had no `pypi` environment.

Publishing is done by `.github/workflows/release.yml` through PyPI Trusted
Publishing: no API token is stored anywhere. Every step below is a manual step
for a maintainer of both the GitHub repository and the PyPI account.

## 1. One-time setup on PyPI (pending publisher)

A pending publisher lets the first workflow run create the project.

1. Sign in at <https://pypi.org> (an account with two-factor auth enabled).
2. Open <https://pypi.org/manage/account/publishing/>.
3. Under "Add a new pending publisher", choose GitHub and fill in exactly:

   | Field | Value |
   |-------|-------|
   | PyPI Project Name | `nomikos-inference` |
   | Owner | `kkkamur07` |
   | Repository name | `nomikos` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

4. Click "Add". The pending publisher reserves nothing until the first upload,
   so publish soon after, or someone else can still register the name.

After the first successful upload the pending publisher becomes a normal
trusted publisher of the project, under "Publishing" on the project page.

## 2. One-time setup on GitHub (environment `pypi`)

The workflow's job runs in the `pypi` environment. GitHub would create it on
first use, but without any protection, so create it by hand first:

1. Repository Settings, Environments, "New environment", name `pypi`.
2. Recommended: "Required reviewers" (yourself), so every publish waits for a
   click; and "Deployment branches and tags": "Selected branches and tags",
   add a tag rule `v*`.

No secrets are needed in the environment.

## 3. Cut the release

The tag must equal `v` plus `[project].version` in `pyproject.toml` (the
workflow refuses a mismatch). A version number can be used on PyPI only once,
even after deleting the file, so check the version first.

```bash
git switch main && git pull
grep '^version' pyproject.toml          # version = "0.4.2"
git tag -a v0.4.2 -m "nomikos-inference 0.4.2"
git push origin v0.4.2
gh release create v0.4.2 --title "nomikos-inference 0.4.2" --generate-notes
```

Publishing the GitHub release starts the workflow. It builds the wheel and
sdist, exports the dependency closure, writes an SBOM, fails on any CRITICAL or
HIGH vulnerability Trivy finds in that closure, attests provenance, uploads to
PyPI, and attaches the SBOM to the release.

Watch it with `gh run watch` (or the Actions tab). If the run waits, approve
the `pypi` deployment. If the Trivy step fails, bump the flagged dependency on a
branch, merge, and rerun with Actions, Release, "Run workflow", tag `v0.4.2`
(nothing was uploaded, so the version is still free). If the tag itself must
move, delete and recreate it before re-running.

## 4. Verify the published package

From a machine without the repository:

```bash
uv tool install nomikos-inference     # or: pipx install nomikos-inference
nomikos --version                      # nomikos 0.4.2
nomikos version
nomikos fetch --list
```

Also check <https://pypi.org/project/nomikos-inference/>: the description
renders and the sidebar links work. Build provenance is a GitHub attestation:
`gh attestation verify <downloaded .whl> --repo kkkamur07/nomikos`.

## 5. Offline use for researchers

`nomikos pair`, `run` and `upgrade` work with the platform. `nomikos fetch` and
`nomikos transcribe` work on a researcher's own images with no platform and,
after one download, no network. Verified on 2026-12-02 against the built 0.4.2
wheel in a fresh Python 3.11 venv, with every network socket blocked for
`fetch --list` and `transcribe`:

```bash
uv tool install nomikos-inference            # or: pipx install nomikos-inference
nomikos fetch --list                          # models and whether each is downloaded
nomikos fetch blla-segment greek-calamari-v1  # online, once (about 29 MB)
nomikos transcribe 0003.jpg --model greek-calamari-v1 --out results/
# 0003.jpg: 54 lines, 8.7s -> results/0003.xml, results/0003.txt
```

- Weights land in `~/.nomikos/hf/cache/` (or `$HF_CACHE_ROOT`), pinned by Hub
  revision and SHA-256. Sizes: `blla-segment` 10 MB, `ppocr-segment` 59 MB, each
  Calamari recognizer about 20 MB, `syriac-ppocr-v1` 121 MB. `nomikos fetch --all`
  downloads all seven (about 266 MB).
- `transcribe` sets `HF_HUB_OFFLINE=1` for itself and never downloads. A model
  that is not there stops it with `run: nomikos fetch <model>`.
- Output per image: `<name>.xml` (PAGE XML 2019, well formed per `xmllint`) and
  `<name>.txt` (one line per segmented line, reading order). `--format` picks one,
  `--segmenter` changes the default `blla-segment`. jpg, png and tif only; a PDF
  has to be converted to images first.
- The cache directory can be copied between machines (same layout, or point
  `HF_CACHE_ROOT` at it): one download, then a USB stick.

The package README (the PyPI page) has the same recipe, plus a Python API
snippet (`run_model`) for researchers who script their own pipeline.

## Optional: TestPyPI dry run

The workflow only targets PyPI. To rehearse by hand first:

1. Create an account on <https://test.pypi.org> and an API token scoped to
   the whole account (the project does not exist there yet).
2. Build and upload from a clean checkout of the release commit:

   ```bash
   rm -rf dist && uv build
   uvx twine check --strict dist/*
   uv publish --publish-url https://test.pypi.org/legacy/ --token <testpypi-token> dist/*
   ```

3. Install from TestPyPI, taking dependencies from real PyPI:

   ```bash
   uv tool install nomikos-inference \
     --index https://test.pypi.org/simple/ \
     --default-index https://pypi.org/simple/ \
     --index-strategy unsafe-best-match
   nomikos --version
   ```

TestPyPI and PyPI are separate: this does not consume the version on PyPI.

## Later releases

Bump `[project].version` in a pull request, merge, then repeat step 3 with the
new tag. To stop old installs from taking work, raise the platform's
`INFERENCE_AGENT_MIN_VERSION` after the release is live.
