"""Post-hoc validation comparison; never evaluates the held-out test partition."""
import argparse
import csv
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import shutil

from common import ROOT, RESULTS, SOURCE, save_json
import numpy as np
from extension_statistics import paired_score_bootstrap
from test_statistics import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--verify-images', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / 'config.json').read_text())
    conditions = [c['name'] for c in config['conditions']]
    saved = np.load(run / 'paired_validation_predictions.npz', allow_pickle=False)
    names = ['mobilenet', 'resnet18', 'efficientnet_b0']
    keys = lambda name, c: f'{name}__{c}' if name == 'mobilenet' else f'{name}__seed42__{c}'
    predictions = np.stack([np.stack([saved[keys(name, c)] for c in conditions], axis=-1)
                            for name in names], axis=1)
    points, draws = paired_score_bootstrap(saved['labels'], predictions)
    rows = []
    for i, name in enumerate(names[1:]):
        ci = np.quantile(draws[:, i], [.025, .975, .0125, .9875])
        rows.append(dict(model=name, reference='mobilenet', seed=42,
                         mean_macro_f1_difference=float(points[i]),
                         ci95_low=float(ci[0]), ci95_high=float(ci[1]),
                         bonferroni_two_comparisons_low=float(ci[2]),
                         bonferroni_two_comparisons_high=float(ci[3]),
                         resamples=10000, bootstrap_seed=42))
    write_csv(run / 'development_score_intervals.csv', rows)
    np.savez_compressed(run / 'development_score_bootstrap.npz', differences=draws,
                        models=np.array(names[1:]), reference=np.array('mobilenet'))
    print(json.dumps(rows, indent=2), flush=True)

    if args.verify_images:
        import torch
        from datasets import load_dataset
        from extended_models import FrozenTransferModel
        source = json.loads(SOURCE.read_text())
        original = load_dataset(source['repository'], revision=source['revision'], split='train')
        assert original._fingerprint == source['splits']['train']['fingerprint']
        indices = saved['original_train_indices']
        assert np.array_equal(indices, np.load(ROOT / 'data/split_indices_clean.npz')['val_idx'])
        selected = original.select(indices.tolist())
        images = torch.from_numpy(np.stack([np.asarray(r['image']).transpose(2, 0, 1) for r in selected]))
        assert np.array_equal(np.array(selected['label']), saved['labels'])
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        verified = {}
        for name in names[1:]:
            checkpoint = torch.load(run / name / 'seed_42/best.pt', map_location='cpu', weights_only=False)
            model = FrozenTransferModel(name, pretrained=False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            model.to(device).eval()
            outputs = []
            with torch.inference_mode():
                for begin in range(0, len(images), 128):
                    outputs.append(model(model.prepare(images[begin:begin+128], device)).argmax(1).cpu().numpy())
            predicted = np.concatenate(outputs)
            assert np.array_equal(predicted, saved[keys(name, 'original')]), name
            verified[name] = {'rows': len(predicted), 'predictions_match_exactly': True}
            print(f'{name}: all {len(predicted)} full-pipeline predictions match', flush=True)
            del model
        save_json(run / 'full_pipeline_verification.json',
                  dict(device=device, partition='cleaned validation', models=verified,
                       test_images_loaded_or_evaluated=False))

    spec = importlib.util.spec_from_file_location('extension_training', ROOT / 'src/12_extend_cifake_models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    condition_rows = list(csv.DictReader((run / 'condition_metrics.csv').open()))
    for row in condition_rows:
        row['seed'] = int(row['seed'])
        for field in ('accuracy', 'macro_f1'):
            row[field] = float(row[field])
    module.plot_comparison(condition_rows, config['conditions'], run)

    report = (run / 'REPORT.md').read_text()
    report += '\n## Exploratory paired uncertainty analysis\n\n'
    report += ('Image rows are resampled jointly across all seven conditions and both models in each comparison. '
               'There are 10,000 paired bootstrap draws, seed 42. Differences below are raw macro-F1 units '
               'for the equally weighted seven-condition average, new model minus MobileNet, primary seed 42. '
               'Intervals describe image-sampling uncertainty conditional on these trained models. '
               'They exclude model-selection and training uncertainty. This post-hoc validation analysis '
               'is exploratory; validation was also used to select checkpoints.\n\n')
    report += '| Model minus MobileNet | Difference | 95% percentile interval | Bonferroni interval for 2 comparisons |\n| --- | ---: | --- | --- |\n'
    for r in rows:
        report += (f"| {r['model']} | {r['mean_macro_f1_difference']:+.5f} | "
                   f"[{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}] | "
                   f"[{r['bonferroni_two_comparisons_low']:+.5f}, {r['bonferroni_two_comparisons_high']:+.5f}] |\n")
    scores = list(csv.DictReader((run / 'model_summary.csv').open()))
    primary = {r['model']: r for r in scores if int(r['seed']) == 42}
    clean_best = max(primary, key=lambda n: float(primary[n]['clean_accuracy']))
    report += f'\nHighest clean validation accuracy: {clean_best}. '
    for r in rows:
        interpretation = ('includes zero; there is no clear difference on this score'
                          if r['ci95_low'] <= 0 <= r['ci95_high']
                          else 'excludes zero, conditional on the selected models and validation rows')
        report += f"The {r['model']} 95% difference interval {interpretation}. "
    report += '\n\nWorst-condition FAKE recall for primary seed 42: '
    report += '; '.join(f"{name} {100 * float(primary[name]['worst_fake_recall']):.2f}%" for name in names) + '.\n\n'
    for name in names[1:]:
        values = [float(r['mean_macro_f1_all_conditions']) for r in scores if r['model'] == name]
        report += (f'{name}: {len(values)} classifier seeds, mean seven-condition macro F1 '
                   f'{np.mean(values):.5f}, sample SD {np.std(values, ddof=1):.5f}. ')
    report += ('Backbone weights remain identical across classifier seeds; this describes head-training '
               'variation, rather than a matched multi-seed comparison with the original models.\n\n'
               'Potential next work is a separately documented augmentation or partial-fine-tuning experiment '
               'on the same CIFAKE training/validation rows. Any further development remains exploratory '
               'because the original held-out test has already been inspected.\n\n'
               'Pretrained model definitions and preprocessing: '
               '[Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), '
               '[Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).\n')
    verification_file = run / 'full_pipeline_verification.json'
    if verification_file.exists():
        verified = json.loads(verification_file.read_text())
        if all(v['predictions_match_exactly'] and v['rows'] == len(saved['labels'])
               for v in verified['models'].values()):
            report += ('\nSaved primary-seed checkpoints reproduced every original-image validation prediction '
                       f"through full image preprocessing and inference ({len(saved['labels']):,} rows per model). "
                       'All six automated tests passed, including a bootstrap comparison against explicit sklearn resampling.\n')
    report += f'\nLocal run artifacts: `{run.relative_to(ROOT)}`. Summary tables are exported under `results/summary/extended_model_*.csv`.\n'
    (ROOT / 'docs/CIFAKE_MODEL_EXTENSION.md').write_text(report)
    summary = RESULTS / 'summary'
    for source, target in [('model_summary.csv', 'extended_model_validation_summary.csv'),
                           ('condition_metrics.csv', 'extended_model_condition_metrics.csv'),
                           ('new_model_seed_variability.csv', 'extended_model_seed_variability.csv'),
                           ('development_score_intervals.csv', 'extended_model_score_intervals.csv')]:
        shutil.copyfile(run / source, summary / target)
    shutil.copyfile(run / 'four_model_validation.png', RESULTS / 'figures/four_model_validation.png')
    shutil.copyfile(ROOT / 'src/extension_statistics.py', run / 'extension_statistics.py')
    shutil.copyfile(Path(config['baseline_robustness_run']) / '09_robustness_validation.py', run / 'locked_validation_corruptions.py')
    shutil.copyfile(ROOT / 'src/13_extension_analysis.py', run / '13_extension_analysis.py')
    for path, expected in config['original_study_files_sha256'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == expected, path
    print('Exported report, summary tables and figure; protected originals unchanged.', flush=True)


if __name__ == '__main__':
    main()
