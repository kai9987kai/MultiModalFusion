# Observatory v5

A self-contained upgrade of Enhanced AI Interface Ultra v4. Open `dist/ObservatoryV5.html` in a recent desktop browser. No server, account, package installation or network access is needed to run it. The downloaded file is roughly 22 MB because it includes the MobileNet v2 image weights, ML backends, charts, CSV parser and font. If a file preview restricts scripts or downloads, save it to your computer and open it in Chrome or Edge.

## First experiment

1. Start with **Triple helix**. The charts and weights are from a recorded CPU run on a synthetic dataset. No training runs automatically.
2. Open **View options**, choose **Prediction error**, then **Update view**. Select **Incorrect** in the legend and drag the plot to inspect the errors. The plot covers all displayed rows. Only the evaluation panel reports the reserved test split.
3. Switch to **Predict** below the charts. Try **Use a row**, **Predict** and **Sweep**. A sweep changes one numeric input across its training range, holding the others fixed. It can generate implausible combinations.
4. Change one setting, select **Train model** and repeat. Compare up to six curves in **Run history**. Reuse restores settings and selected features. It does not restore weights. Use **Model files** to save those.
5. Try **Iris flowers** and inspect the warning. The original colour hint identifies the label on every sample row. Exclude it under **Advanced settings** to test without this shortcut. The iris and house samples are small illustrations, unsuitable for performance claims.

The menu collapses on smaller screens. In the 3D plot, use arrow keys to rotate, plus and minus to zoom, and Home to reset. The table is searchable and paginated. For large datasets the plot shows up to 4,500 evenly spaced rows. The table and trainer retain all rows. Categorical axes use integer positions. Regression colours represent three nearest reference levels.

## Import, train and evaluate

- Load a CSV or TSV with a unique header for each column. The last column is initially selected as the target. A numeric target with more than 12 distinct values initially selects regression. Check both choices before training. Blank values, NA, N/A, null and NaN are treated as missing.
- The model supports residual, compact, wide-dropout and gated MLPs. Choose constant, cosine, one-cycle or plateau learning rates. The trainer updates the optimiser at the beginning of every epoch. Early stopping and optional best-weight restoration use validation loss. Pause and stop take effect at checkpoints. A stopped run can retain completed epochs.
- Advanced settings lets you exclude inputs from modelling while keeping them in the plot and CSV. The quality checks describe the source data. The leak warning detects simple repeated one-column shortcuts and cannot rule out leakage. The split is row-based. For temporal, grouped or repeated observations, prepare an independent evaluation dataset.
- The four disjoint partitions default to 60% training, 15% validation, 10% calibration and 15% test, rounded to rows. The trainer removes unusable targets and can swap rows to keep each class represented in training. This can weaken calibration assumptions. A tiny dataset can lose its calibration split. The report shows the actual counts.
- Only training rows determine feature types, imputation, categorical levels, scaling and regression target standardisation. The validation probe uses up to 64 validation rows. The final evaluation uses the test rows when present, falling back to validation or training with an explicit label.
- Regression uses standardised fitting loss. The displayed predictions, MAE and residuals use original units. When using raw TF.js exports outside the lab, undo the output scaling with `y = output * meta.targetScale.sd + meta.targetScale.mean` when a scale exists.
- Split conformal calibration uses rank `ceil((n + 1) * (1 - alpha))` over the calibration errors. When the rank exceeds the available count, the result is the full label set or an unbounded interval. Coverage relies on exchangeability. A set can be empty at a particular input. MC dropout is a separate sensitivity diagnostic with batch normalisation held fixed. Scores from repeated evaluation on one test split can be misleading.
- The eight monitoring charts cover losses, accuracy or MAE, generalisation gap, schedule, throughput, tensor memory, validation probes and relative parameter drift. Select legend entries to toggle lines. **Explain** performs three seeded permutation trials per evaluated input, on both grouped raw features and encoded features. The UI reports how many were scanned.

## Language and image experiments

Use short sentences and a prompt, then **Pre-train** and **Generate**. Try the Night train preset and change the sampling seed or temperature. **Fine-tune on prompt** preserves learned weights, expands the vocabulary up to 220 entries and restarts optimiser moments. **Rebuild** clears the active model. The model uses an 18-token context and four learned experts. The seed controls shuffling and sampling. Fresh language-model initialisation remains stochastic.

An optional image uses either a 16 × 16 colour and gradient grid or the bundled MobileNet v2 extractor. Each supplies 1,280 values. One image conditions the entire run. This small model cannot establish meaningful image-language alignment from a single pair. The inspector shows routing probabilities, token entropy and the probability change with the image embedding replaced by zeros. This measures sensitivity to conditioning.

## Storage and compatibility

- Save and Load use IndexedDB, with one replaceable slot for each model family. Legacy v4 localStorage keys are checked when no v5 save is available. Access to older browser data requires the same storage origin and may depend on the HTML path.
- Portable JSON contains topology, weights and model metadata. TF.js downloads also retain the separate model JSON, BIN and metadata JSON workflow. To import them, select the three matching files together. Some browsers ask permission for multiple downloads. Import trusted files only.
- The browser stores up to 30 run summaries, including dataset and column names, settings and histories. Run history does not retain the raw training rows, prompts or model weights. Saved models can contain vocabulary, categories, summary statistics and example residuals. Review before sharing. **Reset lab** clears working state. Saved models and history persist. History can be cleared independently.
- CPU is the default. **Diagnostics → Switch backend** cycles through WASM, WebGL and CPU. Unavailable backends are skipped. WASM uses one thread. Language training falls back to CPU for embedding gradients before returning to WASM. Resource limits depend on browser memory and device speed.

## Reference results

The bundled run uses the deterministic generator in `src/scatter.js`. It creates 720 rows across three classes, with additional phase noise on every fifth triplet. Seed 2026, a residual MLP with 64 hidden units, batch size 32, 0.12 dropout, a cosine schedule starting at 0.0015 and 30 epochs produced the following recorded result.

| Measurement | CPU reference |
| --- | ---: |
| Training / validation / calibration / test | 432 / 108 / 72 / 108 |
| Test correct | 101 of 108 |
| Test accuracy | 93.52% |
| Majority class fitted on training, scored on test | 22.22% |
| Macro F1 | 0.9307 |
| Empirical coverage at 90% nominal | 90.74% |
| Restored checkpoint | Epoch 30 |

The three classes are balanced in the complete dataset, with uneven counts in the random test partition. This worked example measures performance only on the synthetic task. Timing and memory figures apply to the recording environment. The raw training trace and model are in `src/reference.json`.

## Build and test

Python 3.10 or later is sufficient to rebuild from the included source. All runtime dependencies and model files are vendored. No package manager is required for the build.

```sh
python build.py
```

For browser tests install Python Playwright, then use the commands below. Each test also accepts `--chromium /absolute/path/to/chromium` for an existing local executable. The backend test explicitly requests SwiftShader for headless WebGL.

```sh
python -m pip install playwright
python -m playwright install chromium
python tests/integration.py
python tests/backends.py
python tests/check_tabular.py
python tests/replay.py
python tests/language_smoke.py dist/ObservatoryV5.html
```

The replay test checks the shipped reference. Floating-point results can differ across browser or engine versions. To intentionally regenerate the reference after changing the dataset or training code, run the commands below in a working copy. The recording script replaces `src/reference.json`. If your expected results change, update the reference assertions and documentation.

```sh
python build.py --fresh
python tests/record_reference.py
python build.py
```

The original upload is preserved byte-for-byte in `original/UltraV4.html`. It still uses external CDNs. The upgraded build retains its 93 DOM IDs. The included test log records the executed checks. Interactions were tested with Chromium using a desktop environment and emulated viewport sizes. Physical phones, hardware-specific GPU performance and other browsers have not been verified.
