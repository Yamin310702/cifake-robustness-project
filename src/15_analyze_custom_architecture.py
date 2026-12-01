"""Independently audit and export a completed custom-architecture validation run."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

from common import ROOT, RESULTS, save_json
from spatial_frequency_cnn import SpatialFrequencyCNN
from test_statistics import write_csv
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
import torch


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / 'config.json').read_text())
    assert json.loads((run / 'progress.json').read_text())['status'] == 'complete'
    assert json.loads((run / 'verification.json').read_text())['protected_originals_unchanged']
    # These exports intentionally change during analysis; allow repeat analysis.
    # The training run already checked ALL protected paths before its first export.
    owned_exports = {RESULTS / 'summary/artifact_manifest.json', ROOT / 'docs/CUSTOM_ARCHITECTURE_RESULTS.md',
                     RESULTS / 'figures/custom_architecture_robustness.png',
                     RESULTS / 'figures/custom_rgb_only_training.png', RESULTS / 'figures/custom_rgb_frequency_training.png'}
    owned_exports.update((RESULTS / 'summary').glob('custom_architecture_*'))
    for path, expected in config['protected_before_sha256'].items():
        if Path(path) in owned_exports:
            continue
        assert digest(path) == expected, f'Protected pre-run artifact changed: {path}'
    archive = np.load(run / 'paired_validation_predictions.npz', allow_pickle=False)
    labels = archive['labels']
    indices = archive['original_train_indices']
    assert np.array_equal(indices, np.load(ROOT / 'data/split_indices_clean.npz')['val_idx'])
    assert len(labels) == 9766 and np.array_equal(np.bincount(labels), [4766, 5000])
    assert digest(ROOT / 'data/split_indices_clean.npz') == config['clean_indices_sha256']
    rows = json.loads((run / 'condition_metrics.json').read_text())
    transitions = []
    for r in rows:
        p = archive[f'{r["model"]}__seed{r["seed"]}__{r["condition"]}']
        assert len(p) == len(labels) and np.isin(p, [0, 1]).all()
        assert np.isclose(accuracy_score(labels, p), r['accuracy'], atol=1e-12)
        assert np.isclose(f1_score(labels, p, labels=[0, 1], average='macro'), r['macro_f1'], atol=1e-12)
        recalls = recall_score(labels, p, labels=[0, 1], average=None, zero_division=0)
        np.testing.assert_allclose(recalls, [r['fake_recall'], r['real_recall']], atol=1e-12)
        assert np.isclose(np.mean(p == 1), r['predicted_real_fraction'], atol=1e-12)
        assert confusion_matrix(labels, p, labels=[0, 1]).tolist() == r['confusion_matrix']
        original = archive[f'{r["model"]}__seed{r["seed"]}__original']
        transitions.append(dict(model=r['model'], seed=r['seed'], condition=r['condition'],
                                correct_to_incorrect=int(np.sum((original == labels) & (p != labels))),
                                incorrect_to_correct=int(np.sum((original != labels) & (p == labels))),
                                always_correct=int(np.sum((original == labels) & (p == labels))),
                                always_incorrect=int(np.sum((original != labels) & (p != labels)))))
    write_csv(run / 'error_transitions.csv', transitions)
    summaries = list(csv.DictReader((run / 'model_summary.csv').open()))
    for r in summaries:
        selected = [v for v in rows if v['model'] == r['model'] and v['seed'] == int(r['seed'])]
        assert len(selected) == len(config['conditions'])
        assert np.isclose(np.mean([v['macro_f1'] for v in selected]), float(r['mean_macro_f1_all_conditions']), atol=1e-12)
        assert np.isclose(min(v['fake_recall'] for v in selected), float(r['worst_fake_recall']), atol=1e-12)
    checkpoints = []
    for variant in config['variants']:
        for seed in config['seeds']:
            folder = run / variant / f'seed_{seed}'
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            history = list(csv.DictReader((folder / 'history.csv').open()))
            best = min(history, key=lambda r: float(r['validation_loss']))
            assert int(best['epoch']) == checkpoint['epoch']
            assert float(best['validation_loss']) == checkpoint['validation_loss']
            torch.manual_seed(seed)
            model = SpatialFrequencyCNN(variant)
            initial = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            checked = ['rgb_branch.0.weight', 'classifier.0.weight']
            if variant == 'rgb_frequency':
                checked += ['frequency_branch.0.weight', 'gate.0.weight']
            assert all(not torch.equal(initial[k], model.state_dict()[k]) for k in checked), 'A learned component remained at its seeded initial weights'
            count = sum(p.numel() for p in model.parameters())
            assert count == checkpoint['config']['parameters'] and all(p.requires_grad for p in model.parameters())
            clean = np.load(folder / 'clean_predictions.npz', allow_pickle=False)
            assert np.array_equal(clean['predictions'], archive[f'{variant}__seed{seed}__original'])
            assert np.array_equal(clean['labels'], labels) and np.array_equal(clean['original_train_indices'], indices)
            checkpoints.append(dict(model=variant, seed=seed, parameters=count, best_epoch=checkpoint['epoch'],
                                    epochs_completed=len(history), validation_loss=checkpoint['validation_loss'],
                                    path=str((folder / 'best.pt').relative_to(ROOT)), sha256=digest(folder / 'best.pt')))
    verification = dict(run=str(run.relative_to(ROOT)), all_condition_rows_recomputed=len(rows),
                        checkpoints_strict_reload_and_best_loss_verified=checkpoints,
                        validation_labels_and_indices_verified=True, protected_originals_unchanged=True,
                        rgb_frequency_gate_and_classifier_weights_changed_from_initialization=True,
                        analysis_manifest_and_custom_exports_intentionally_updated=True,
                        new_test_images_loaded_or_evaluated=False)
    save_json(run / 'independent_verification.json', verification)
    shutil.copyfile(ROOT / 'src/15_analyze_custom_architecture.py', run / '15_analyze_custom_architecture.py')
    log = RESULTS / 'logs/14_train_spatial_frequency.log'
    if log.exists() and str(run) in log.read_text(errors='replace'):
        shutil.copyfile(log, run / 'training.log')

    primary = {r['model']: r for r in summaries if int(r['seed']) == 42}
    interval_path = run / 'exploratory_score_intervals.csv'
    intervals = list(csv.DictReader(interval_path.open())) if interval_path.exists() else []
    explanation = ['# Custom CIFAKE architecture: verified results', '',
                   '## မြန်မာလို ရှင်းလင်းချက်', '',
                   'CIFAKE dataset နဲ့ cleaned split ကိုပဲ ဆက်သုံးထားပါတယ်။ RGB-only CNN နဲ့ RGB + frequency CNN ကို pretrained weights မသုံးဘဲ အစကနေ လေ့ကျင့်ထားပါတယ်။ Model တစ်ခုလုံးကို လေ့ကျင့်ခြင်းဖြစ်ပြီး fine-tuning မဟုတ်ပါဘူး။', '',
                   'Seed 42 ရဲ့ validation ရလဒ်များ —', '',
                   '| Model | မူလပုံ accuracy | Conditions ၇ ခု ပျမ်းမျှ macro-F1 | အနိမ့်ဆုံး FAKE recall |',
                   '| --- | ---: | ---: | ---: |']
    for name, r in primary.items():
        explanation.append(f'| {name} | {float(r["clean_accuracy"]):.2%} | {float(r["mean_macro_f1_all_conditions"]):.4f} | {float(r["worst_fake_recall"]):.2%} |')
    explanation += ['', 'ပျမ်းမျှ macro-F1 က မူလပုံ၊ JPEG နဲ့ blur conditions အားလုံးကို တူညီတဲ့အလေးချိန်နဲ့ ပေါင်းတွက်ထားတာပါ။ Accuracy မြင့်ခြင်းတစ်ခုတည်းနဲ့ robustness ပိုကောင်းတယ်လို့ မဆုံးဖြတ်သင့်ပါဘူး။', '',
                    '## Paired development-score intervals', '',
                    '| Comparison, seed 42 | Mean macro-F1 difference | 95% paired interval | Interpretation |',
                    '| --- | ---: | --- | --- |']
    for r in intervals:
        low, high = float(r['ci95_low']), float(r['ci95_high'])
        if low <= 0 <= high:
            note = 'Interval includes zero; no clear difference on this score.'
        elif low > 0:
            note = 'Positive conditional validation difference; exploratory.'
        else:
            note = 'Negative conditional validation difference; exploratory.'
        explanation.append(f'| {r["model"]} minus {r["reference"]} | {float(r["mean_macro_f1_difference"]):+.5f} | [{low:+.5f}, {high:+.5f}] | {note} |')
    if 'rgb_frequency' in primary:
        fusion = primary['rgb_frequency']
        mobile = primary['mobilenet']
        relation = 'နိမ့်ပါတယ်' if float(fusion['mean_macro_f1_all_conditions']) < float(mobile['mean_macro_f1_all_conditions']) else 'မြင့်ပါတယ်'
        explanation += ['', '## အရေးကြီးသော တွေ့ရှိချက်', '',
                        f'Model အသစ်ရဲ့ clean accuracy က {float(fusion["clean_accuracy"]):.2%} ဖြစ်ပါတယ်။ Conditions ၇ ခု ပျမ်းမျှ macro-F1 က {float(fusion["mean_macro_f1_all_conditions"]):.4f} ဖြစ်ပြီး MobileNet ရဲ့ {float(mobile["mean_macro_f1_all_conditions"]):.4f} ထက် {relation}။ ဒါကြောင့် clean accuracy တစ်ခုတည်းနဲ့ model ပိုကောင်းတယ်လို့ မဆိုနိုင်ပါဘူး။']
        blur = next((r for r in rows if r['model'] == 'rgb_frequency' and r['seed'] == 42 and r['condition'] == 'blur_r1.0'), None)
        if blur is not None:
            explanation += ['', f'Blur radius 1.0 မှာ FAKE recall က {blur["fake_recall"]:.2%} သာ ရှိပြီး ပုံအားလုံးရဲ့ {blur["predicted_real_fraction"]:.2%} ကို REAL လို့ ခန့်မှန်းပါတယ်။ ဒါက ဒီ condition မှာ REAL ဘက်ကို ခန့်မှန်းမှု စောင်းသွားကြောင်း ပြပါတယ်။ Frequency branch က blur ကို ပိုခံနိုင်မယ်ဆိုတဲ့ ယူဆချက်ကို ဒီပထမစမ်းသပ်မှုက မထောက်ခံပါဘူး။', '',
                            'The measured failure is a useful negative result. A possible explanation is reliance on blur-sensitive spectral cues, but the current ablation does not prove that mechanism. A separately planned augmentation/paired-consistency experiment is a possible next step; it is not part of this completed run.']
    explanation += ['', 'These are raw F1 units, not percentages. Bootstrap draws condition on fixed selected checkpoints and omit model-selection/training uncertainty. The complete CSV also provides Bonferroni intervals for the two comparisons.', '',
                    '## Training record', '', '| Model | Seed | Parameters | Selected epoch | Epochs completed |',
                    '| --- | ---: | ---: | ---: | ---: |']
    for r in checkpoints:
        explanation.append(f'| {r["model"]} | {r["seed"]} | {r["parameters"]:,} | {r["best_epoch"]} | {r["epochs_completed"]} |')
    explanation += ['', 'The primary comparison was fixed to seed 42, not selected from the best seed. All other seeds and their sample SD are retained in the exported tables. The RGB-only control has fewer parameters, so an improvement cannot be attributed solely to frequency information. Existing CNN/MobileNet references have different architecture and training budgets.', '',
                    'The original test was already examined in the earlier study. This is exploratory validation development with no new test evaluation or claim of confirmed research novelty. Original artifacts were hash-verified unchanged before export.', '',
                    f'Independent audit recomputed all {len(rows)} condition rows and strictly reloaded all {len(checkpoints)} checkpoints, verifying best clean-validation-loss selection.', '',
                    f'Full run: `{run.relative_to(ROOT)}`. Architecture and protocol: [CUSTOM_ARCHITECTURE_PLAN.md](CUSTOM_ARCHITECTURE_PLAN.md).', '',
                    '![Primary-seed robustness comparison](../results/figures/custom_architecture_robustness.png)', '',
                    '## Full per-seed comparison', '', (run / 'REPORT.md').read_text()]
    report_path = ROOT / 'docs/CUSTOM_ARCHITECTURE_RESULTS.md'
    report_path.write_text('\n'.join(explanation) + '\n')
    exports = [('model_summary.csv', 'custom_architecture_summary.csv'),
               ('condition_metrics.csv', 'custom_architecture_conditions.csv'),
               ('seed_variability.csv', 'custom_architecture_seed_variability.csv'),
               ('error_transitions.csv', 'custom_architecture_error_transitions.csv'),
               ('independent_verification.json', 'custom_architecture_verification.json')]
    if interval_path.exists():
        exports.append(('exploratory_score_intervals.csv', 'custom_architecture_score_intervals.csv'))
    for src, target in exports:
        shutil.copyfile(run / src, RESULTS / 'summary' / target)
    shutil.copyfile(run / 'robustness_comparison.png', RESULTS / 'figures/custom_architecture_robustness.png')
    for name in config['variants']:
        shutil.copyfile(run / name / 'seed_42/training_curves.png', RESULTS / 'figures' / f'custom_{name}_training.png')
    manifest_path = RESULTS / 'summary/artifact_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    additions = [ROOT / 'src/spatial_frequency_cnn.py', ROOT / 'src/14_train_spatial_frequency.py',
                 ROOT / 'src/15_analyze_custom_architecture.py', ROOT / 'tests/test_spatial_frequency_cnn.py',
                 ROOT / 'docs/CUSTOM_ARCHITECTURE_PLAN.md', report_path]
    additions += list((RESULTS / 'summary').glob('custom_architecture_*')) + list((RESULTS / 'figures').glob('custom_*'))
    for p in additions:
        manifest['files'][str(p.relative_to(ROOT))] = digest(p)
    for p in manifest['files']:
        manifest['files'][p] = digest(ROOT / p)
    manifest['last_updated'] = datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat()
    manifest['custom_architecture'] = dict(run=str(run.relative_to(ROOT)), variants=config['variants'], seeds=config['seeds'], test_evaluated=False)
    manifest['files'] = dict(sorted(manifest['files'].items()))
    save_json(manifest_path, manifest)
    print(f'Independently verified {len(rows)} condition rows and {len(checkpoints)} checkpoints. Exported {report_path}', flush=True)
    print(json.dumps(primary, indent=2), flush=True)


if __name__ == '__main__':
    main()
