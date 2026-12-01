"""Validation-only CIFAKE blur adaptation: matched CE and paired consistency."""
import argparse
from datetime import datetime
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo
from hashlib import sha256

from common import ROOT, RESULTS, DATA, save_json
from training_data import load_clean_training_data
from spatial_frequency_cnn import spectrum_from_uint8, prepare_inputs
from blur_training import PairedSpatialFrequencyCNN, blur_view, paired_losses
from extension_statistics import paired_score_bootstrap
from test_statistics import write_csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location('custom_training', ROOT / 'src/14_train_spatial_frequency.py')
custom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(custom)
STRATEGIES = ['clean_continue', 'blur_ce', 'blur_consistency']


def train_epoch(model, loader, device, optimizer, strategy, rng, args):
    model.train()
    sums = torch.zeros(5, device=device)
    count = 0
    schedule = sha256()
    for images, labels, clean_spectrum in loader:
        if strategy == 'clean_continue':
            altered, altered_spectrum = images, clean_spectrum
        else:
            altered, altered_spectrum, radii = blur_view(images, rng, args.radius_min, args.radius_max)
            schedule.update(images.numpy().tobytes())
            schedule.update(radii.tobytes())
        rgb, freq = prepare_inputs(torch.cat([images, altered]), device, torch.cat([clean_spectrum, altered_spectrum]))
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, features = model.forward_with_features(rgb, freq)
        n = len(labels)
        weight_f = args.feature_weight if strategy == 'blur_consistency' else 0.
        weight_p = args.prediction_weight if strategy == 'blur_consistency' else 0.
        loss, ce, feature, prediction = paired_losses(logits[:n], logits[n:], features[:n], features[n:], labels, weight_f, weight_p)
        loss.backward()
        optimizer.step()
        correct = .5 * ((logits[:n].detach().argmax(1) == labels).sum() + (logits[n:].detach().argmax(1) == labels).sum())
        sums += torch.stack([loss.detach() * n, ce.detach() * n, feature.detach() * n, prediction.detach() * n, correct])
        count += n
    objective, ce, feature, prediction, accuracy = (sums / count).cpu().tolist()
    if not np.isfinite([objective, ce, feature, prediction, accuracy]).all():
        raise ValueError('Non-finite training statistics')
    return dict(train_objective=objective, train_loss=ce, train_feature_distance=feature,
                train_symmetric_kl=prediction, train_accuracy=accuracy,
                paired_schedule_sha256=schedule.hexdigest() if strategy != 'clean_continue' else '')


def validate(model, views, labels, device, batch_size):
    model.eval()
    values, outputs = {}, {}
    with torch.inference_mode():
        for name, (images, spectrum) in views.items():
            total_loss = torch.zeros((), device=device)
            predictions = []
            for begin in range(0, len(labels), batch_size):
                rgb, freq = prepare_inputs(images[begin:begin+batch_size], device, spectrum[begin:begin+batch_size])
                logits = model(rgb, freq)
                target = labels[begin:begin+batch_size].to(device)
                total_loss += F.cross_entropy(logits, target, reduction='sum')
                predictions.append(logits.argmax(1).cpu().numpy())
            pred = np.concatenate(predictions)
            outputs[name] = pred
            values[name] = dict(loss=total_loss.item() / len(labels), accuracy=float(np.mean(pred == labels.numpy())))
    score = .5 * values['original']['loss'] + .5 * np.mean([v['loss'] for k, v in values.items() if k != 'original'])
    if not np.isfinite(score):
        raise ValueError('Non-finite selection score')
    return float(score), values, outputs


def save_checkpoint(path, model, epoch, score, clean_accuracy, config):
    torch.save(dict(model_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    epoch=epoch, selection_score=score, clean_accuracy=clean_accuracy, config=config), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--strategies', nargs='+', choices=STRATEGIES, default=STRATEGIES)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=.0001)
    parser.add_argument('--radius-min', type=float, default=.2)
    parser.add_argument('--radius-max', type=float, default=1.5)
    parser.add_argument('--feature-weight', type=float, default=.1)
    parser.add_argument('--prediction-weight', type=float, default=.1)
    parser.add_argument('--max-clean-drop-pp', type=float, default=1.)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error('Training settings must be positive')
    if not 0 <= args.radius_min <= args.radius_max or min(args.feature_weight, args.prediction_weight) < 0 or not 0 <= args.max_clean_drop_pp <= 100:
        parser.error('Invalid radius, consistency weight or clean retention floor')
    if len(set(args.seeds)) != len(args.seeds) or 42 not in args.seeds or len(set(args.strategies)) != len(args.strategies):
        parser.error('Use distinct strategies/seeds and include seed 42')
    device = torch.device(('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.smoke_test:
        pixels = torch.from_numpy(np.random.default_rng(42).integers(0, 256, (8, 3, 32, 32), dtype=np.uint8))
        loader = DataLoader(TensorDataset(pixels, torch.arange(8) % 2, spectrum_from_uint8(pixels)), batch_size=4)
        for strategy in args.strategies:
            custom.seed_everything(42)
            model = PairedSpatialFrequencyCNN('rgb_frequency').to(device)
            result = train_epoch(model, loader, device, torch.optim.Adam(model.parameters(), lr=args.learning_rate), strategy, np.random.default_rng(42), args)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            print(strategy, str(device), result, flush=True)
        return

    source = (args.source_run or Path(json.loads((RESULTS / 'custom_architecture/latest_run.json').read_text())['run_directory'])).resolve()
    source_config = json.loads((source / 'config.json').read_text())
    assert json.loads((source / 'progress.json').read_text())['status'] == 'complete'
    baseline_run = Path(source_config['baseline_robustness_run'])
    baseline_config = json.loads((baseline_run / 'config.json').read_text())
    paths = [DATA / 'split_indices_clean.npz', RESULTS / 'dataset_source.json', RESULTS / 'cleanup_summary.json',
             ROOT / 'protocols/final_test_protocol.json', ROOT / 'output/pdf/CIFAKE_Final_Project_Report.pdf',
             source / 'config.json', source / 'paired_validation_predictions.npz', source / 'model_summary.csv',
             baseline_run / 'paired_predictions.npz']
    paths += list((RESULTS / 'summary').glob('*')) + list((RESULTS / 'figures').glob('*')) + list((ROOT / 'docs').glob('*.md'))
    paths += list((source).glob('*/seed_*/best.pt'))
    for name in ['cnn', 'mobilenet', 'robustness', 'test', 'model_extension', 'custom_architecture']:
        pointer = RESULTS / name / 'latest_run.json'
        if pointer.exists():
            paths.append(pointer)
            if name == 'test':
                test_run = Path(json.loads(pointer.read_text())['run_directory'])
                paths += [test_run / 'metrics.json', test_run / 'paired_predictions.npz']
    for item in baseline_config['checkpoints'].values():
        assert custom.digest(item['path']) == item['sha256']
        paths.append(Path(item['path']))
    protected = {str(p): custom.digest(p) for p in paths if p.is_file()}
    now = datetime.now(ZoneInfo('Asia/Seoul'))
    output = RESULTS / 'blur_adaptation' / now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    print('Blur adaptation run:', output, 'device:', device, flush=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(device=str(device), started_at=now.isoformat(), source_run=str(source),
                  conditions=source_config['conditions'], baseline_robustness_run=str(baseline_run),
                  scope='Exploratory known-blur validation adaptation; original test previously examined; no new test evaluation',
                  architecture='Same RGB/frequency CNN; all 256386 learned parameters trainable; checkpoint keys unchanged',
                  classification='FAKE=0 REAL=1; mean of clean/altered cross entropy, no softmax before CE',
                  augmentation='50% clean and 50% freshly blurred supervised views, except clean_continue uses two clean copies; native Pillow GaussianBlur; FFT recomputed from altered pixels',
                  paired_objective='CE + feature_weight * mean cosine distance + prediction_weight * symmetric KL; only blur_consistency adds nonzero weights; both views receive gradients',
                  checkpoint_selection='Minimum 0.5*clean validation CE + 0.5*mean blur validation CE at radii 0.5/1.0/1.5, subject to per-seed source clean accuracy minus max_clean_drop_pp; epoch 0 eligible fallback',
                  optimizer=dict(name='Adam', lr=args.learning_rate, betas=[.9, .999], eps=1e-8, weight_decay=0, state_reset=True),
                  primary_seed=42, primary_score='Mean macro-F1 across three fixed blur validation conditions',
                  test_images_loaded_or_evaluated=False, protected_before_sha256=protected,
                  versions={n: importlib.metadata.version(n) for n in ['torch', 'torchvision', 'numpy', 'Pillow', 'datasets', 'scikit-learn']})
    save_json(output / 'config.json', config)
    for name in ['16_train_blur_adaptation.py', 'blur_training.py', 'spatial_frequency_cnn.py', '14_train_spatial_frequency.py',
                 'training_data.py', 'common.py', 'extension_statistics.py', 'test_statistics.py']:
        shutil.copyfile(ROOT / 'src' / name, output / name)
    shutil.copyfile(ROOT / 'docs/BLUR_ADAPTATION_PLAN.md', output / 'BLUR_ADAPTATION_PLAN.md')
    spec = importlib.util.spec_from_file_location('blur_corruptions', baseline_run / '09_robustness_validation.py')
    corruptions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corruptions)
    assert corruptions.CONDITIONS == config['conditions']
    shutil.copyfile(baseline_run / '09_robustness_validation.py', output / 'locked_validation_corruptions.py')
    train, validation, info = load_clean_training_data()
    assert info['source'] == source_config['source'] and info['clean_indices_sha256'] == source_config['clean_indices_sha256']
    config.update(info)
    save_json(output / 'config.json', config)
    train_images, train_labels = train.images[train.indices], train.labels[train.indices]
    images, labels = validation.images[validation.indices], validation.labels[validation.indices]
    del train, validation
    indices = np.load(DATA / 'split_indices_clean.npz')['val_idx']
    originals = np.load(source / 'paired_validation_predictions.npz', allow_pickle=False)
    baseline = np.load(baseline_run / 'paired_predictions.npz', allow_pickle=False)
    for archive in [originals, baseline]:
        assert np.array_equal(archive['original_train_indices'], indices) and np.array_equal(archive['labels'], labels.numpy())
    print('Preparing clean spectra and fixed validation monitor views...', flush=True)
    train_set = TensorDataset(train_images, train_labels, spectrum_from_uint8(train_images))
    views = {'original': (images, spectrum_from_uint8(images))}
    for c in config['conditions']:
        if c['family'] == 'blur':
            pixels = torch.from_numpy(np.stack([np.asarray(corruptions.degrade(Image.fromarray(p.numpy().transpose(1, 2, 0)), c)).transpose(2, 0, 1) for p in images]))
            views[c['name']] = pixels, spectrum_from_uint8(pixels)
    records = []
    initial_scores = {}
    for seed in args.seeds:
        source_checkpoint = source / 'rgb_frequency' / f'seed_{seed}' / 'best.pt'
        checkpoint = torch.load(source_checkpoint, map_location='cpu', weights_only=True)
        model = PairedSpatialFrequencyCNN('rgb_frequency').to(device)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        initial_score, initial_values, initial_predictions = validate(model, views, labels, device, args.batch_size)
        for condition, p in initial_predictions.items():
            assert np.array_equal(p, originals[f'rgb_frequency__seed{seed}__{condition}'])
        initial_scores[seed] = dict(score=initial_score, values=initial_values,
                                    clean_floor=initial_values['original']['accuracy'] - args.max_clean_drop_pp / 100)
        del model
        for strategy in args.strategies:
            custom.seed_everything(seed)
            model = PairedSpatialFrequencyCNN('rgb_frequency').to(device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(seed), num_workers=0)
            rng = np.random.default_rng(seed)
            folder = output / strategy / f'seed_{seed}'
            folder.mkdir(parents=True)
            run_config = {**config, 'strategy': strategy, 'seed': seed, 'source_checkpoint': str(source_checkpoint),
                          'source_checkpoint_sha256': custom.digest(source_checkpoint), 'initial_selection': initial_scores[seed]}
            save_json(folder / 'config.json', run_config)
            save_json(folder / 'epoch_0_validation.json', initial_scores[seed])
            best_score, best_epoch, stale = initial_score, 0, 0
            save_checkpoint(folder / 'best.pt', model, 0, initial_score, initial_values['original']['accuracy'], run_config)
            history = []
            for epoch in range(1, args.epochs + 1):
                begin = time.perf_counter()
                row = train_epoch(model, loader, device, optimizer, strategy, rng, args)
                score, values, _ = validate(model, views, labels, device, args.batch_size)
                clean_accuracy = values['original']['accuracy']
                eligible = clean_accuracy + 1e-12 >= initial_scores[seed]['clean_floor']
                improved = eligible and score < best_score
                if improved:
                    best_score, best_epoch, stale = score, epoch, 0
                    save_checkpoint(folder / 'best.pt', model, epoch, score, clean_accuracy, run_config)
                else:
                    stale += 1
                row.update(epoch=epoch, validation_loss=score, validation_accuracy=clean_accuracy,
                           validation_blur_accuracy=float(np.mean([v['accuracy'] for k, v in values.items() if k != 'original'])),
                           eligible=eligible, selected_improvement=improved, seconds=time.perf_counter() - begin)
                for name, value in values.items():
                    row[f'{name}_validation_loss'] = value['loss']
                history.append(row)
                write_csv(folder / 'history.csv', history)
                print(f'{strategy} seed {seed} epoch {epoch:02d}/{args.epochs}: clean={clean_accuracy:.2%}, mean blur={row["validation_blur_accuracy"]:.2%}, score={score:.4f}, eligible={eligible}, {row["seconds"]:.1f}s', flush=True)
                save_json(output / 'progress.json', dict(status='training', strategy=strategy, seed=seed, epoch=epoch,
                                                        best_epoch=best_epoch, best_score=best_score))
                if stale >= args.patience:
                    print(f'Early stopping {strategy} seed {seed}, selected epoch {best_epoch}', flush=True)
                    break
            selected = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(selected['model_state_dict'], strict=True)
            score, values, selected_predictions = validate(model, views, labels, device, args.batch_size)
            assert np.isclose(score, selected['selection_score'], atol=1e-6)
            assert values['original']['accuracy'] + 1e-12 >= initial_scores[seed]['clean_floor']
            save_json(folder / 'selected_validation.json', dict(best_epoch=best_epoch, epochs_completed=len(history), score=score, values=values,
                                                              clean_floor=initial_scores[seed]['clean_floor']))
            np.savez_compressed(folder / 'monitor_predictions.npz', labels=labels.numpy(), original_train_indices=indices, **selected_predictions)
            custom.training_plot(history, best_epoch, f'{strategy} - seed {seed} - train/monitor CE', folder / 'training_curves.png')
            records.append(dict(strategy=strategy, seed=seed, folder=folder))
            del model, optimizer
    save_json(output / 'source_monitor_scores.json', initial_scores)

    # Check identical stochastic blur schedules on epochs available in BOTH methods.
    if 'blur_ce' in args.strategies and 'blur_consistency' in args.strategies:
        import csv
        for seed in args.seeds:
            a = list(csv.DictReader((output / 'blur_ce' / f'seed_{seed}' / 'history.csv').open()))
            b = list(csv.DictReader((output / 'blur_consistency' / f'seed_{seed}' / 'history.csv').open()))
            assert all(x['paired_schedule_sha256'] == y['paired_schedule_sha256'] for x, y in zip(a, b))
    rows, predictions = [], {}
    for c in config['conditions']:
        name = c['name']
        if name in views:
            raw, spectrum = views[name]
        else:
            raw = torch.from_numpy(np.stack([np.asarray(corruptions.degrade(Image.fromarray(p.numpy().transpose(1, 2, 0)), c)).transpose(2, 0, 1) for p in images]))
            spectrum = spectrum_from_uint8(raw)
        for r in records:
            model = PairedSpatialFrequencyCNN('rgb_frequency').to(device)
            selected = torch.load(r['folder'] / 'best.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(selected['model_state_dict'], strict=True)
            p = custom.predict(model, raw, spectrum, device, args.batch_size)
            if name in views:
                assert np.array_equal(p, np.load(r['folder'] / 'monitor_predictions.npz')[name])
            key = f'{r["strategy"]}__seed{r["seed"]}__{name}'
            predictions[key] = p
            result = custom.metrics(labels.numpy(), p)
            rows.append(dict(model=r['strategy'], seed=r['seed'], condition=name, family=c['family'], strength=c['strength'], **result))
            print(f'{key}: accuracy={result["accuracy"]:.2%}, F1={result["macro_f1"]:.4f}', flush=True)
            del model
        for seed in args.seeds:
            p = originals[f'rgb_frequency__seed{seed}__{name}']
            predictions[f'source_original__seed{seed}__{name}'] = p
            rows.append(dict(model='source_original', seed=seed, condition=name, family=c['family'], strength=c['strength'], **custom.metrics(labels.numpy(), p)))
        p = baseline[f'mobilenet__{name}']
        predictions[f'mobilenet__seed42__{name}'] = p
        rows.append(dict(model='mobilenet', seed=42, condition=name, family=c['family'], strength=c['strength'], **custom.metrics(labels.numpy(), p)))
        save_json(output / 'progress.json', dict(status='robustness_evaluation', condition=name))
    np.savez_compressed(output / 'paired_validation_predictions.npz', labels=labels.numpy(), original_train_indices=indices, **predictions)
    save_json(output / 'condition_metrics.json', rows)
    write_csv(output / 'condition_metrics.csv', [{k: v for k, v in r.items() if k != 'confusion_matrix'} for r in rows])
    summaries = []
    for model, seed in dict.fromkeys((r['model'], r['seed']) for r in rows):
        selected = [r for r in rows if r['model'] == model and r['seed'] == seed]
        clean = next(r for r in selected if r['condition'] == 'original')
        summaries.append(dict(model=model, seed=seed, clean_accuracy=clean['accuracy'],
                              mean_blur_macro_f1=float(np.mean([r['macro_f1'] for r in selected if r['family'] == 'blur'])),
                              mean_blur_accuracy=float(np.mean([r['accuracy'] for r in selected if r['family'] == 'blur'])),
                              mean_macro_f1_all_conditions=float(np.mean([r['macro_f1'] for r in selected])),
                              worst_fake_recall=min(r['fake_recall'] for r in selected)))
    write_csv(output / 'model_summary.csv', summaries)
    variability = []
    for model in args.strategies + ['source_original']:
        selected = [r for r in summaries if r['model'] == model]
        row = dict(model=model, seeds=len(selected))
        for field in ['clean_accuracy', 'mean_blur_macro_f1', 'mean_blur_accuracy', 'mean_macro_f1_all_conditions', 'worst_fake_recall']:
            values = [r[field] for r in selected]
            row[field+'_mean'] = float(np.mean(values))
            row[field+'_sample_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        variability.append(row)
    write_csv(output / 'seed_variability.csv', variability)
    if all(m in args.strategies for m in STRATEGIES):
        names = ['source_original'] + STRATEGIES
        blur_conditions = [c['name'] for c in config['conditions'] if c['family'] == 'blur']
        values = np.stack([np.stack([predictions[f'{m}__seed42__{c}'] for c in blur_conditions], axis=-1) for m in names], axis=1)
        points, draws = paired_score_bootstrap(labels.numpy(), values)
        contrasts = [('blur_ce', 'clean_continue', points[1]-points[0], draws[:, 1]-draws[:, 0]),
                     ('blur_consistency', 'blur_ce', points[2]-points[1], draws[:, 2]-draws[:, 1]),
                     ('blur_consistency', 'source_original', points[2], draws[:, 2])]
        intervals = []
        samples = []
        for model, reference, point, sample in contrasts:
            ci = np.quantile(sample, [.025, .975, .05/6, 1-.05/6])
            intervals.append(dict(model=model, reference=reference, seed=42, mean_blur_macro_f1_difference=float(point),
                                  ci95_low=float(ci[0]), ci95_high=float(ci[1]), bonferroni_three_low=float(ci[2]), bonferroni_three_high=float(ci[3])))
            samples.append(sample)
        write_csv(output / 'exploratory_blur_intervals.csv', intervals)
        np.savez_compressed(output / 'blur_bootstrap_samples.npz', differences=np.stack(samples, axis=1), models=np.array([v['model'] for v in intervals]), references=np.array([v['reference'] for v in intervals]))
    custom.comparison_plot(rows, config['conditions'], output / 'robustness_comparison.png')
    for path, expected in protected.items():
        assert custom.digest(path) == expected, f'Protected original changed: {path}'
    save_json(output / 'verification.json', dict(protected_originals_unchanged=True, test_images_loaded_or_evaluated=False,
              matching_blur_schedules_checked=True, selected_monitor_predictions_reproduced=True, selected_clean_floors_satisfied=True,
              source_monitor_predictions_match_original=True, checkpoints={str(r['folder'].relative_to(output) / 'best.pt'): custom.digest(r['folder'] / 'best.pt') for r in records}))
    save_json(output / 'progress.json', dict(status='complete', strategies=args.strategies, seeds=args.seeds))
    save_json(RESULTS / 'blur_adaptation/latest_run.json', dict(run_directory=str(output)))
    print('Completed blur adaptation:', output, flush=True)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
