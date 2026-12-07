# Experiment and result archives

These bundles contain only pre-proposal work and the source/training/evaluation runs that support RQ1 and RQ2. Historical pre-proposal CNN runs are retained; superseded post-proposal archives and the separate November held-out test study are outside this publication scope. Local originals remain on disk. The `latest` column identifies the selected runs. Headline research-question comparisons are in [RESEARCH_QUESTIONS_RESULTS.md](../../docs/RESEARCH_QUESTIONS_RESULTS.md).

Included where available: configuration and source snapshots, training histories, selected-epoch metrics, per-condition results, paired row-level predictions, bootstrap samples/intervals, figures, reports, integrity checks and execution/recovery logs. Earlier pre-proposal runs are provenance records, not extra independent replications of the headline comparison. The analysis bundle has no training completion flag.

Dataset downloads, model weights, extracted tensor feature caches, virtual environments and temporary/smoke runs are excluded. CIFAKE images must be downloaded from the pinned source; weights must be regenerated or supplied separately. Embedded example figures are diagnostic plots, not a redistribution of the dataset.

| Phase | Scope | Run | Latest | Files | Download size | Archive |
| --- | --- | --- | --- | ---: | ---: | --- |
| preparation_and_execution_logs | pre-proposal + RQ1/RQ2 execution logs | snapshot | yes | 24 | 0.16 MiB | [ZIP](preparation_and_execution_logs.zip) |
| cnn | pre-proposal | 20261019_143324_406896 | historical pre-proposal | 13 | 0.11 MiB | [ZIP](cnn__20261019_143324_406896.zip) |
| cnn | pre-proposal | 20261019_144313_889242 | yes | 13 | 0.11 MiB | [ZIP](cnn__20261019_144313_889242.zip) |
| mobilenet | pre-proposal | 20261019_144842_105594 | yes | 13 | 0.11 MiB | [ZIP](mobilenet__20261019_144842_105594.zip) |
| robustness | pre-proposal | 20261019_151333_745283 | yes | 14 | 0.38 MiB | [ZIP](robustness__20261019_151333_745283.zip) |
| analysis | pre-proposal | 20261019_152322_426607 | yes | 20 | 0.75 MiB | [ZIP](analysis__20261019_152322_426607.zip) |
| model_extension | RQ1 source models | 20261127_020036_811761 | yes | 42 | 0.52 MiB | [ZIP](model_extension__20261127_020036_811761.zip) |
| custom_architecture | RQ1 custom model / RQ2 source | 20261127_024102_959385 | yes | 53 | 1.05 MiB | [ZIP](custom_architecture__20261127_024102_959385.zip) |
| blur_adaptation | RQ2 training | 20261127_064735_876332 | yes | 80 | 1.66 MiB | [ZIP](blur_adaptation__20261127_064735_876332.zip) |
| motion_defocus | RQ1/RQ2 evaluation conditions | 20261203_172557_611719 | yes | 24 | 1.07 MiB | [ZIP](motion_defocus__20261203_172557_611719.zip) |
| combined_degradation | RQ1/RQ2 evaluation conditions | 20261203_173648_141253 | yes | 26 | 1.61 MiB | [ZIP](combined_degradation__20261203_173648_141253.zip) |
| research_questions | RQ1/RQ2 consolidated results | 20261203_182609_187999 | yes | 45 | 8.79 MiB | [ZIP](research_questions__20261203_182609_187999.zip) |

## Integrity and reproduction

[manifest.json](manifest.json) records SHA-256 digests for every ZIP and every member. ZIP metadata is fixed so packaging the same inputs yields the same bytes. To verify a downloaded ZIP on macOS, run `shasum -a 256 <archive.zip>` and compare with its manifest entry.

Run `python scripts/package_experiment_results.py` to rebuild the bundles from local results. This requires the original timestamped run folders; a fresh clone contains these ZIP archives and the curated results, rather than unpacked run trees. Use the root README to regenerate training/evaluation outputs.

Saved configurations and code snapshots retain original author-machine paths and software versions for provenance. They are not a portable checkpoint install or a promise of bit-for-bit results on a different device. Paired predictions and bootstrap samples can be inspected without dataset images or checkpoint weights; NPZ archives contain numeric arrays and can be read with `numpy.load(..., allow_pickle=False)`.

Motion/defocus and blur→JPEG bundles are retained because those are explicit RQ1/RQ2 evaluation conditions. Custom-model training and its RGB-only construction control support RQ1; Gaussian adaptation and its clean-continuation control support RQ2. They are not additional research questions.

The historical held-out study was already examined, but its results are outside this repository snapshot. RQ1/RQ2 remain exploratory validation analyses; removing an old publication artifact does not restore an unseen test set. The pre-proposal locked protocol remains as a historical planning document.
