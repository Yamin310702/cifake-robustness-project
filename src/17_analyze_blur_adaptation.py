"""Audit and export completed exploratory CIFAKE blur-adaptation results."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from common import ROOT, RESULTS, save_json
from blur_training import PairedSpatialFrequencyCNN
from test_statistics import write_csv
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / 'config.json').read_text())
    assert json.loads((run / 'progress.json').read_text())['status'] == 'complete'
    assert json.loads((run / 'verification.json').read_text())['protected_originals_unchanged']
    owned = {RESULTS / 'summary/artifact_manifest.json', ROOT / 'docs/BLUR_ADAPTATION_RESULTS.md'}
    owned.update((RESULTS / 'summary').glob('blur_adaptation_*'))
    owned.update((RESULTS / 'figures').glob('blur_adaptation_*'))
    for path, expected in config['protected_before_sha256'].items():
        if Path(path) not in owned:
            assert digest(path) == expected, path
    saved = np.load(run / 'paired_validation_predictions.npz', allow_pickle=False)
    labels, indices = saved['labels'], saved['original_train_indices']
    assert np.array_equal(indices, np.load(ROOT / 'data/split_indices_clean.npz')['val_idx'])
    assert len(labels) == 9766 and np.array_equal(np.bincount(labels), [4766, 5000])
    rows = json.loads((run / 'condition_metrics.json').read_text())
    transitions = []
    for r in rows:
        p = saved[f'{r["model"]}__seed{r["seed"]}__{r["condition"]}']
        assert np.isin(p, [0, 1]).all() and len(p) == len(labels)
        np.testing.assert_allclose([accuracy_score(labels, p), f1_score(labels, p, average='macro', labels=[0, 1]),
                                    *recall_score(labels, p, average=None, labels=[0, 1], zero_division=0), np.mean(p == 1)],
                                   [r['accuracy'], r['macro_f1'], r['fake_recall'], r['real_recall'], r['predicted_real_fraction']], rtol=0, atol=1e-12)
        assert confusion_matrix(labels, p, labels=[0, 1]).tolist() == r['confusion_matrix']
        original = saved[f'{r["model"]}__seed{r["seed"]}__original']
        transitions.append(dict(model=r['model'], seed=r['seed'], condition=r['condition'],
                                correct_to_incorrect=int(np.sum((original == labels) & (p != labels))),
                                incorrect_to_correct=int(np.sum((original != labels) & (p == labels)))))
    write_csv(run / 'error_transitions.csv', transitions)
    summaries = list(csv.DictReader((run / 'model_summary.csv').open()))
    for r in summaries:
        selected = [v for v in rows if v['model'] == r['model'] and v['seed'] == int(r['seed'])]
        assert len(selected) == 7
        clean = next(v for v in selected if v['condition'] == 'original')
        blur = [v for v in selected if v['family'] == 'blur']
        np.testing.assert_allclose([float(r[k]) for k in ['clean_accuracy', 'mean_blur_macro_f1', 'mean_blur_accuracy', 'mean_macro_f1_all_conditions', 'worst_fake_recall']],
                                   [clean['accuracy'], np.mean([v['macro_f1'] for v in blur]), np.mean([v['accuracy'] for v in blur]),
                                    np.mean([v['macro_f1'] for v in selected]), min(v['fake_recall'] for v in selected)], rtol=0, atol=1e-12)
    for r in csv.DictReader((run / 'seed_variability.csv').open()):
        selected = [s for s in summaries if s['model'] == r['model']]
        assert int(r['seeds']) == len(selected)
        for field in ['clean_accuracy', 'mean_blur_macro_f1', 'mean_blur_accuracy', 'mean_macro_f1_all_conditions', 'worst_fake_recall']:
            values = [float(s[field]) for s in selected]
            np.testing.assert_allclose(float(r[field+'_mean']), np.mean(values), rtol=0, atol=1e-12)
            if len(values) > 1:
                np.testing.assert_allclose(float(r[field+'_sample_sd']), np.std(values, ddof=1), rtol=0, atol=1e-12)
    checkpoint_rows = []
    for strategy in config['strategies']:
        for seed in config['seeds']:
            folder = run / strategy / f'seed_{seed}'
            history = list(csv.DictReader((folder / 'history.csv').open()))
            initial = json.loads((folder / 'epoch_0_validation.json').read_text())
            eligible = [(0, initial['score'])]
            for r in history:
                score = .5 * float(r['original_validation_loss']) + .5 * np.mean([float(r[f'blur_r{x}_validation_loss']) for x in ['0.5', '1.0', '1.5']])
                np.testing.assert_allclose(score, float(r['validation_loss']), rtol=0, atol=1e-12)
                ok = float(r['validation_accuracy']) + 1e-12 >= initial['clean_floor']
                assert ok == (r['eligible'] == 'True')
                if ok:
                    eligible.append((int(r['epoch']), score))
            best_epoch, best_score = min(eligible, key=lambda v: v[1])
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            assert checkpoint['epoch'] == best_epoch and checkpoint['selection_score'] == best_score
            assert checkpoint['clean_accuracy'] + 1e-12 >= initial['clean_floor']
            model = PairedSpatialFrequencyCNN('rgb_frequency')
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            assert all(p.requires_grad for p in model.parameters())
            source_path = Path(checkpoint['config']['source_checkpoint'])
            assert digest(source_path) == checkpoint['config']['source_checkpoint_sha256']
            source_weights = torch.load(source_path, map_location='cpu', weights_only=True)['model_state_dict']
            for key in ['rgb_branch.0.weight', 'frequency_branch.0.weight', 'gate.0.weight', 'classifier.0.weight']:
                equal = torch.equal(source_weights[key], checkpoint['model_state_dict'][key])
                assert equal if best_epoch == 0 else not equal
            monitor = np.load(folder / 'monitor_predictions.npz')
            for name in ['original', 'blur_r0.5', 'blur_r1.0', 'blur_r1.5']:
                assert np.array_equal(monitor[name], saved[f'{strategy}__seed{seed}__{name}'])
            assert np.array_equal(monitor['labels'], labels) and np.array_equal(monitor['original_train_indices'], indices)
            checkpoint_rows.append(dict(strategy=strategy, seed=seed, selected_epoch=best_epoch,
                                        epochs_completed=len(history), clean_accuracy=checkpoint['clean_accuracy'], clean_floor=initial['clean_floor'],
                                        path=str((folder / 'best.pt').relative_to(ROOT)), sha256=digest(folder / 'best.pt')))
    if 'blur_ce' in config['strategies'] and 'blur_consistency' in config['strategies']:
        for seed in config['seeds']:
            a = list(csv.DictReader((run / 'blur_ce' / f'seed_{seed}' / 'history.csv').open()))
            b = list(csv.DictReader((run / 'blur_consistency' / f'seed_{seed}' / 'history.csv').open()))
            assert all(x['paired_schedule_sha256'] == y['paired_schedule_sha256'] for x, y in zip(a, b))
    intervals_path = run / 'exploratory_blur_intervals.csv'
    intervals = list(csv.DictReader(intervals_path.open())) if intervals_path.exists() else []
    primary = {r['model']: r for r in summaries if int(r['seed']) == 42}
    if intervals:
        samples = np.load(run / 'blur_bootstrap_samples.npz')
        assert samples['differences'].shape == (10000, 3)
        for i, r in enumerate(intervals):
            assert samples['models'][i] == r['model'] and samples['references'][i] == r['reference']
            difference = float(primary[r['model']]['mean_blur_macro_f1']) - float(primary[r['reference']]['mean_blur_macro_f1'])
            np.testing.assert_allclose(difference, float(r['mean_blur_macro_f1_difference']), rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.quantile(samples['differences'][:, i], [.025, .975, .05/6, 1-.05/6]),
                                       [float(r[k]) for k in ['ci95_low', 'ci95_high', 'bonferroni_three_low', 'bonferroni_three_high']], rtol=0, atol=1e-12)
    verification = dict(run=str(run.relative_to(ROOT)), independently_recomputed_condition_rows=len(rows),
                        checkpoints_and_constrained_selection_verified=checkpoint_rows,
                        original_artifacts_unchanged_before_export=True, matched_blur_schedules_verified=True,
                        blur_score_intervals_checked=True, no_new_test_evaluation=True)
    save_json(run / 'independent_verification.json', verification)
    report = ['# CIFAKE blur adaptation - validation results', '', '## မြန်မာလို ရှင်းလင်းချက်', '',
              'CIFAKE နဲ့ cleaned split မပြောင်းဘဲ မူလ RGB + frequency model ကို ဆက်လေ့ကျင့်ထားပါတယ်။ Clean-only ဆက်လေ့ကျင့်ခြင်း၊ clean/blur ပုံတွဲနဲ့ classification လေ့ကျင့်ခြင်း၊ consistency loss ထပ်ထည့်ခြင်းတို့ကို တူညီတဲ့ source checkpoint ကနေ စမ်းထားပါတယ်။', '',
              f'Clean accuracy က seed တစ်ခုချင်းစီရဲ့ မူလ accuracy ထက် {config["max_clean_drop_pp"]:g} percentage point ထက်ပိုမကျတဲ့ checkpoint တွေထဲက clean/blur validation loss အကောင်းဆုံးကို ရွေးထားပါတယ်။ ဒါက validation ပေါ်က စည်းမျဉ်းဖြစ်ပြီး ပုံအသစ်တွေအတွက် အာမခံချက် မဟုတ်ပါဘူး။', '',
              'အဓိက seed 42 ရလဒ်များ —', '',
              '| Model / training | Clean accuracy | Mean blur accuracy | Mean blur macro-F1 | All 7 mean macro-F1 | Worst FAKE recall |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in ['source_original', 'clean_continue', 'blur_ce', 'blur_consistency', 'mobilenet']:
        if name in primary:
            r = primary[name]
            report.append(f'| {name} | {float(r["clean_accuracy"]):.2%} | {float(r["mean_blur_accuracy"]):.2%} | {float(r["mean_blur_macro_f1"]):.4f} | {float(r["mean_macro_f1_all_conditions"]):.4f} | {float(r["worst_fake_recall"]):.2%} |')
    if 'blur_consistency' in primary:
        before, after = primary['source_original'], primary['blur_consistency']
        blur_delta = 100 * (float(after['mean_blur_accuracy']) - float(before['mean_blur_accuracy']))
        clean_delta = 100 * (float(after['clean_accuracy']) - float(before['clean_accuracy']))
        report += ['', '### ရလဒ်ရဲ့ အဓိပ္ပာယ်', '',
                   f'Consistency training ပြီးနောက် seed 42 ရဲ့ ပျမ်းမျှ blur accuracy က {float(before["mean_blur_accuracy"]):.2%} ကနေ {float(after["mean_blur_accuracy"]):.2%} သို့ ပြောင်းလာပါတယ်။ ကွာခြားချက်က {blur_delta:+.2f} percentage points ဖြစ်ပါတယ်။ Clean accuracy က {float(before["clean_accuracy"]):.2%} ကနေ {float(after["clean_accuracy"]):.2%} သို့ ပြောင်းပြီး {clean_delta:+.2f} percentage points ကွာပါတယ်။', '',
                   'ဒီရလဒ်က သင်ယူထားတဲ့ blur range အတွင်းရှိ တူညီသော validation ပုံတွေမှာ ရလာတာပါ။ မတွေ့ဖူးတဲ့ generator၊ dataset သို့မဟုတ် corruption အသစ်တွေအတွက် အလားတူရမယ်လို့ မဆိုနိုင်သေးပါဘူး။']
        original_blur = next(r for r in rows if r['model'] == 'source_original' and r['seed'] == 42 and r['condition'] == 'blur_r1.0')
        adapted_blur = next(r for r in rows if r['model'] == 'blur_consistency' and r['seed'] == 42 and r['condition'] == 'blur_r1.0')
        report += ['', f'Blur radius 1.0 မှာ FAKE recall က {original_blur["fake_recall"]:.2%} ကနေ {adapted_blur["fake_recall"]:.2%} သို့ ပြောင်းလာပြီး REAL recall က {adapted_blur["real_recall"]:.2%} ရပါတယ်။ ပုံအားလုံးထဲမှာ REAL လို့ ခန့်မှန်းတဲ့အချိုးက {original_blur["predicted_real_fraction"]:.2%} ကနေ {adapted_blur["predicted_real_fraction"]:.2%} သို့ ပြောင်းလာပါတယ်။ ဒီလို class နှစ်ခုလုံးရဲ့ recall ကို ကြည့်မှ accuracy တက်လာရတဲ့ အကြောင်းကို ပိုနားလည်နိုင်ပါတယ်။']
    report += ['', 'Mean blur ဆိုတာ radius 0.5/1.0/1.5 ရလဒ်သုံးခုကို တူညီတဲ့အလေးချိန်နဲ့ ပျမ်းမျှယူထားတာပါ။ Seed 42 ကို ကြိုတင်သတ်မှတ်ထားပြီး အကောင်းဆုံး seed ကို နောက်မှ ရွေးထားတာ မဟုတ်ပါဘူး။', '',
               '## Paired exploratory intervals: mean blur macro-F1', '',
               '| Comparison | Difference | 95% interval | Conditional interpretation |', '| --- | ---: | --- | --- |']
    for r in intervals:
        low, high = float(r['ci95_low']), float(r['ci95_high'])
        interpretation = 'includes zero' if low <= 0 <= high else ('positive difference' if low > 0 else 'negative difference')
        report.append(f'| {r["model"]} minus {r["reference"]} | {float(r["mean_blur_macro_f1_difference"]):+.5f} | [{low:+.5f}, {high:+.5f}] | {interpretation} |')
    report += ['', 'Intervals are in raw F1 units, conditional on selected checkpoints. There are 10,000 paired image-row draws, seed 42. They omit training and model-selection uncertainty; the same validation set selected checkpoints. Bonferroni intervals for the three comparisons are included in the CSV. These are exploratory, not confirmatory results.', '',
               '## Class recalls under blur: primary seed 42', '',
               '| Training | Blur radius | Accuracy | FAKE recall | REAL recall | Predicted REAL |',
               '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['seed'] == 42 and r['family'] == 'blur':
            report.append(f'| {r["model"]} | {r["strength"]} | {r["accuracy"]:.2%} | {r["fake_recall"]:.2%} | {r["real_recall"]:.2%} | {r["predicted_real_fraction"]:.2%} |')
    report += ['', '## Selected checkpoints', '', '| Strategy | Seed | Selected epoch | Epochs completed | Clean accuracy floor |',
               '| --- | ---: | ---: | ---: | ---: |']
    for r in checkpoint_rows:
        report.append(f'| {r["strategy"]} | {r["seed"]} | {r["selected_epoch"]} | {r["epochs_completed"]} | {r["clean_floor"]:.2%} |')
    report += ['', 'Epoch 0 means the original source checkpoint was retained. All trainable weights were eligible for updating; the architecture and number of parameters are unchanged. `clean_continue` uses the same two-view CE exposure and optimizer-step budget but two clean copies. `blur_ce` and `blur_consistency` use identical radii/shuffle schedules on shared epochs; different selected epochs/stopping times remain a limitation.', '',
               'Training plots show averaged two-view training CE versus balanced clean/blur validation CE. Training accuracy averages both supervised views; plotted validation accuracy is clean-only. Full training objective, cosine distance and symmetric KL are recorded separately in history.csv.', '',
               '## All-seed variation', '', '| Strategy | Seeds | Mean clean accuracy | SD | Mean blur macro-F1 | SD |',
               '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in csv.DictReader((run / 'seed_variability.csv').open()):
        sd_clean = float(r['clean_accuracy_sample_sd']) if r['clean_accuracy_sample_sd'] else float('nan')
        sd_blur = float(r['mean_blur_macro_f1_sample_sd']) if r['mean_blur_macro_f1_sample_sd'] else float('nan')
        report.append(f'| {r["model"]} | {r["seeds"]} | {float(r["clean_accuracy_mean"]):.2%} | {sd_clean:.5f} | {float(r["mean_blur_macro_f1_mean"]):.4f} | {sd_blur:.5f} |')
    report += ['', 'SDs are sample SDs across matched source/model-training seeds, not confidence intervals. The original MobileNet is a single-seed reference with different architecture/training.', '',
               'The original test was already examined in the earlier study. This adapts to known blur severities within the training range and uses blurred validation for selection; no generalization to unseen corruptions or generators is established. JPEG was not augmented and its full results remain in the condition table. No new test images were loaded or evaluated. Source checkpoints, original reports and final PDF were preserved.', '',
               f'Independent verification checked {len(rows)} condition rows, {len(checkpoint_rows)} checkpoint selections, clean floors, paired schedules and interval quantiles.', '',
               f'Full run: `{run.relative_to(ROOT)}`. [Protocol](BLUR_ADAPTATION_PLAN.md).', '',
               '![Validation comparison](../results/figures/blur_adaptation_robustness.png)', '',
               'Training uses [paired consistency ideas from DCPT](https://arxiv.org/abs/2604.10102), with our stated weights and selection policy; this is not an exact reproduction or a novel-architecture claim.']
    report_path = ROOT / 'docs/BLUR_ADAPTATION_RESULTS.md'
    report_path.write_text('\n'.join(report) + '\n')
    shutil.copyfile(ROOT / 'src/17_analyze_blur_adaptation.py', run / '17_analyze_blur_adaptation.py')
    log = RESULTS / 'logs/16_train_blur_adaptation.log'
    if log.exists() and str(run) in log.read_text(errors='replace'):
        shutil.copyfile(log, run / 'training.log')
    for source, target in [('model_summary.csv', 'summary.csv'), ('condition_metrics.csv', 'conditions.csv'),
                           ('seed_variability.csv', 'seed_variability.csv'), ('error_transitions.csv', 'error_transitions.csv'),
                           ('independent_verification.json', 'verification.json')]:
        shutil.copyfile(run / source, RESULTS / 'summary' / f'blur_adaptation_{target}')
    if intervals_path.exists():
        shutil.copyfile(intervals_path, RESULTS / 'summary/blur_adaptation_intervals.csv')
    shutil.copyfile(run / 'robustness_comparison.png', RESULTS / 'figures/blur_adaptation_robustness.png')
    for strategy in config['strategies']:
        shutil.copyfile(run / strategy / 'seed_42/training_curves.png', RESULTS / 'figures' / f'blur_adaptation_{strategy}_training.png')
    manifest_path = RESULTS / 'summary/artifact_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    additions = [ROOT / 'src/blur_training.py', ROOT / 'src/16_train_blur_adaptation.py', ROOT / 'src/17_analyze_blur_adaptation.py',
                 ROOT / 'tests/test_blur_training.py', ROOT / 'docs/BLUR_ADAPTATION_PLAN.md', report_path]
    additions += list((RESULTS / 'summary').glob('blur_adaptation_*')) + list((RESULTS / 'figures').glob('blur_adaptation_*'))
    for path in additions:
        manifest['files'][str(path.relative_to(ROOT))] = digest(path)
    for name in manifest['files']:
        manifest['files'][name] = digest(ROOT / name)
    manifest['files'] = dict(sorted(manifest['files'].items()))
    manifest['last_updated'] = datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat()
    manifest['blur_adaptation'] = dict(run=str(run.relative_to(ROOT)), source_run=config['source_run'], strategies=config['strategies'], seeds=config['seeds'], new_test_evaluation=False)
    save_json(manifest_path, manifest)
    print(f'Audited {len(rows)} metric rows and {len(checkpoint_rows)} checkpoints. Exported {report_path}', flush=True)
    print(json.dumps(primary, indent=2), flush=True)


if __name__ == '__main__':
    main()
