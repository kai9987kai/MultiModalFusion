# MultiModalFusion · Observatory v5

Train small models for text, images and CSV data in your browser. The standalone app includes TensorFlow.js, the MobileNet v2 weights and the charting tools. It works offline without a server or an account.

**[Download the repository](https://github.com/kai9987kai/MultiModalFusion/archive/refs/heads/main.zip)** · [User guide](OBSERVATORY.md) · [Verification results](verification/test-results.txt)

## Start here

Extract the repository ZIP and open `index.html` in Chrome or Edge. Keep the `dist/model` folder alongside it. The three scripts in that folder provide the image model locally. No build step is required.

### Get the single-file app

Open `dist/restore.html` and select all four `ObservatoryV5-Source.zip.001` through `.004` files together. Choose **Save HTML** to get the portable app or **Save ZIP** for the original source bundle. The browser verifies both files locally before enabling downloads.

Alternatively, run `python restore.py` in the repository root. It checks both SHA-256 digests and writes `dist/ObservatoryV5.html` and `dist/ObservatoryV5-Source.zip`. Only the standalone HTML is needed to run the lab on another computer.

## First experiments

1. **Explore the sample.** The Triple helix dataset opens with a recorded 30-epoch CPU run. In **View options**, colour the plot by **Prediction error** and highlight incorrect points.
2. **Train a model.** Load your own CSV or choose Iris flowers or House prices. Check the target and task. Under **Advanced settings**, exclude any input that reveals the label, then select **Train model**.
3. **Compare runs.** Change one setting, train again and open **Run history**. Overlay up to six curves, inspect the test results and compare against the baseline.
4. **Try text and images.** In **Language & image**, add a corpus, pre-train and generate a continuation. Inspect the routing weights for each token and see how an optional image changes the probabilities.

## Capabilities

- Classification and regression with residual, compact, wide and gated networks, four learning rate schedules, pause, resume, early stopping and checkpoint restoration.
- Interactive 3D feature plots, searchable CSV tables, eight training charts, prediction sweeps, permutation importance, anomaly scans and uncertainty estimates.
- A small four-expert language model with vocabulary expansion, prompt fine-tuning, seeded sampling, local colour and edge features, and MobileNet v2 image embeddings.
- CPU, WASM and WebGL backends, memory diagnostics, debug logs, themes and saved runs. Language training temporarily uses CPU when WASM is selected.
- IndexedDB model storage, portable JSON files, TF.js model downloads, prediction CSVs and training reports.

## Verification

The included model classified 101 of 108 held-out synthetic rows correctly (93.52%). The CPU replay reproduced all 30 epochs and the same weight bytes in the recorded Chromium environment. This small example illustrates the workflow. It cannot establish performance on your own data. The language model is an experimental next-token predictor with a single conditioning image per run.

See the [recorded test results](verification/test-results.txt), [checksums](verification/SHA256SUMS.txt), [reference run](src/reference.json) and [dependency credits](DEPENDENCIES.md). The [original v4 application](original/UltraV4.html) remains available.

## Build from source

The [source modules](src/) and [vendored dependencies](vendor/) are included. With Python 3.10 or later, run the following from the repository root.

```sh
python build.py
```

The build writes `dist/ObservatoryV5.html`. Run `python build_site.py` to also regenerate `index.html` and its local model scripts from source. The four archive parts preserve the original v5 release independently of later source changes.

See the [full guide](OBSERVATORY.md#build-and-test) for test setup and the reference recording procedure. With Playwright installed, check the repository entry point and browser downloads with the following commands.

```sh
python tests/integration.py --html index.html
python tests/restore.py
```

To verify a clean checkout, run `sha256sum -c verification/SHA256SUMS.txt` from the root. After restoring the two original artifacts, check them with `sha256sum -c verification/RELEASE.sha256`.

[License](LICENSE) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md)
