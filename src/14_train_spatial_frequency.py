"""Train an exploratory RGB/frequency CNN and RGB-only ablation on CIFAKE.

Both are trained from scratch, not fine-tuned. No test images are loaded.
"""
import argparse
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import random
import shutil
import time
from zoneinfo import ZoneInfo

from common import ROOT, RESULTS, DATA, save_json
from training_data import load_clean_training_data
from spatial_frequency_cnn import SpatialFrequencyCNN, spectrum_from_uint8, prepare_inputs
from extension_statistics import paired_score_bootstrap
from test_statistics import write_csv
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(labels, predicted):
    report = classification_report(labels, predicted, labels=[0, 1], target_names=['FAKE', 'REAL'],
                                   output_dict=True, zero_division=0)
    return dict(accuracy=accuracy_score(labels, predicted), macro_f1=report['macro avg']['f1-score'],
                fake_recall=report['FAKE']['recall'], real_recall=report['REAL']['recall'],
                predicted_real_fraction=float(np.mean(predicted == 1)),
                confusion_matrix=confusion_matrix(labels, predicted, labels=[0, 1]).tolist())


def epoch_pass(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels, spectrum in loader:
            rgb, spectrum = prepare_inputs(images, device, spectrum)
            labels = labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(rgb, spectrum)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(labels)
            correct += (logits.detach().argmax(1) == labels).sum()
            total += len(labels)
    loss = loss_sum.item() / total
    if not np.isfinite(loss):
        raise ValueError('Non-finite training/validation loss')
    return loss, correct.item() / total


def predict(model, images, spectrum, device, batch_size):
    model.eval()
    result = []
    with torch.inference_mode():
        for begin in range(0, len(images), batch_size):
            rgb, freq = prepare_inputs(images[begin:begin + batch_size], device, spectrum[begin:begin + batch_size])
            result.append(model(rgb, freq).argmax(1).cpu().numpy())
    return np.concatenate(result)


def training_plot(history, best_epoch, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field in zip(axes, ('loss', 'accuracy')):
        for part in ('train', 'validation'):
            ax.plot([r['epoch'] for r in history], [r[f'{part}_{field}'] for r in history], label=part)
        ax.axvline(best_epoch, color='gray', ls='--')
        ax.set(xlabel='Epoch', ylabel=field.title())
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def comparison_plot(rows, conditions, path):
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(r['model'] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, family in enumerate(['jpeg', 'blur']):
        selected = [c for c in conditions if c['family'] in ['original', family]]
        for model in models:
            values = [next(r for r in rows if r['model'] == model and r['seed'] == 42 and r['condition'] == c['name']) for c in selected]
            for row, field in enumerate(['accuracy', 'macro_f1']):
                ax = axes[row, col]
                ax.plot(range(len(values)), [v[field] * 100 for v in values], marker='o', label=model)
                ax.set_xticks(range(len(values)), ['Original'] + [str(c['strength']) for c in selected[1:]])
                ax.set(ylabel='Accuracy (%)' if row == 0 else 'Macro F1 (%)',
                       xlabel='JPEG quality (4:2:0)' if family == 'jpeg' else 'Blur radius (pixels)', ylim=(0, 103))
                ax.grid(alpha=.2)
        axes[0, col].legend(fontsize=8)
    fig.suptitle('Custom architecture - validation only - primary seed 42')
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', nargs='+', choices=['rgb_only', 'rgb_frequency'], default=['rgb_only', 'rgb_frequency'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    parser.add_argument('--smoke-test', action='store_true', help='Exercise synthetic gradient steps on selected device; do not load datasets or write results')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error('Training settings must be positive')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants) or 42 not in args.seeds:
        parser.error('Use distinct variants and seeds, including primary seed 42')
    device = torch.device(('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.smoke_test:
        seed_everything(42)
        images = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
        data = TensorDataset(images, torch.arange(8) % 2, spectrum_from_uint8(images))
        for variant in args.variants:
            model = SpatialFrequencyCNN(variant).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            loss, accuracy = epoch_pass(model, DataLoader(data, batch_size=4), device, optimizer)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            print(f'{variant} {device} smoke: loss={loss:.4f}, accuracy={accuracy:.2%}', flush=True)
        return

    baseline_run = Path(json.loads((RESULTS / 'robustness/latest_run.json').read_text())['run_directory'])
    baseline_config = json.loads((baseline_run / 'config.json').read_text())
    protected_paths = [DATA / 'split_indices_clean.npz', RESULTS / 'dataset_source.json',
                       RESULTS / 'cleanup_summary.json', ROOT / 'protocols/final_test_protocol.json',
                       ROOT / 'output/pdf/CIFAKE_Final_Project_Report.pdf', baseline_run / 'paired_predictions.npz']
    protected_paths += list((RESULTS / 'summary').glob('*')) + list((ROOT / 'docs').glob('*.md'))
    protected_paths += list((RESULTS / 'figures').glob('*'))
    for name, item in baseline_config['checkpoints'].items():
        assert digest(item['path']) == item['sha256'], f'{name} original checkpoint mismatch'
        protected_paths.append(Path(item['path']))
    for pointer in ['cnn', 'mobilenet', 'robustness', 'test', 'model_extension']:
        path = RESULTS / pointer / 'latest_run.json'
        if path.exists():
            protected_paths.append(path)
            if pointer == 'test':
                test_run = Path(json.loads(path.read_text())['run_directory'])
                protected_paths += [test_run / 'metrics.json', test_run / 'paired_predictions.npz']
    preservation = {str(p): digest(p) for p in protected_paths if p.is_file()}
    started = datetime.now(ZoneInfo('Asia/Seoul'))
    output = RESULTS / 'custom_architecture' / started.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    print('New custom architecture run:', output, 'device:', device, flush=True)
    config = {**vars(args), 'device': str(device), 'started_at': started.isoformat(),
              'scope': 'CIFAKE-only exploratory validation development after original held-out study; no new test claims',
              'architecture_claim': 'Custom RGB/frequency implementation informed by published spatial-frequency methods; no established research novelty',
              'initialization': 'random weights; all learned parameters trainable; no pretrained weights or fine-tuning',
              'preprocessing': 'Native RGB 32x32 /127.5 -1; CPU luminance mean-centering, ortho FFT2, fftshift, log1p magnitude, per-image standardization epsilon 1e-6',
              'frequency_notes': 'Full log-magnitude spectrum; phase discarded; both branches derive from the same possibly degraded pixels',
              'optimizer': {'name': 'Adam', 'lr': args.learning_rate, 'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': 0},
              'training': 'clean original images only; unweighted cross entropy; no augmentation; no consistency loss; no LR scheduler',
              'checkpoint_selection': 'strictly lowest clean validation loss, min_delta 0; early stopping with stated patience',
              'comparison': 'Primary seed 42; all individual seeds and sample SD; equally weighted mean macro F1 across seven fixed validation conditions; report clean accuracy and worst FAKE recall',
              'limits': 'RGB-only ablation shares spatial design but has fewer parameters; original published baselines have different architectures/training budgets and a single seed',
              'conditions': baseline_config['conditions'], 'baseline_robustness_run': str(baseline_run),
              'test_images_loaded_or_evaluated': False, 'protected_before_sha256': preservation,
              'versions': {n: importlib.metadata.version(n) for n in ['torch', 'torchvision', 'numpy', 'Pillow', 'datasets', 'scikit-learn']},
              'determinism': 'Seed each run; explicit shuffled DataLoader generator; deterministic algorithms warn_only; MPS/device bitwise reproducibility not guaranteed'}
    save_json(output / 'config.json', config)
    for name in ['14_train_spatial_frequency.py', 'spatial_frequency_cnn.py', 'training_data.py', 'common.py', 'extension_statistics.py', 'test_statistics.py']:
        shutil.copyfile(ROOT / 'src' / name, output / name)
    shutil.copyfile(ROOT / 'docs/CUSTOM_ARCHITECTURE_PLAN.md', output / 'CUSTOM_ARCHITECTURE_PLAN.md')
    spec = importlib.util.spec_from_file_location('locked_custom_corruptions', baseline_run / '09_robustness_validation.py')
    corruptions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corruptions)
    assert corruptions.CONDITIONS == config['conditions']
    shutil.copyfile(baseline_run / '09_robustness_validation.py', output / 'locked_validation_corruptions.py')
    train, validation, info = load_clean_training_data()
    assert info['source'] == baseline_config['source'] and info['clean_indices_sha256'] == baseline_config['clean_indices_sha256']
    config.update(info)
    save_json(output / 'config.json', config)
    train_images, train_labels = train.images[train.indices], train.labels[train.indices]
    val_images, labels = validation.images[validation.indices], validation.labels[validation.indices]
    del train, validation
    indices = np.load(DATA / 'split_indices_clean.npz', allow_pickle=False)['val_idx']
    baselines = np.load(baseline_run / 'paired_predictions.npz', allow_pickle=False)
    assert np.array_equal(indices, baselines['original_train_indices']) and np.array_equal(labels.numpy(), baselines['labels'])
    print('Preparing deterministic CPU frequency inputs for clean train/validation...', flush=True)
    train_spectrum = spectrum_from_uint8(train_images)
    val_spectrum = spectrum_from_uint8(val_images)
    train_set = TensorDataset(train_images, train_labels, train_spectrum)
    val_set = TensorDataset(val_images, labels, val_spectrum)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model_runs = []
    for variant in args.variants:
        for seed in args.seeds:
            seed_everything(seed)
            folder = output / variant / f'seed_{seed}'
            folder.mkdir(parents=True)
            model = SpatialFrequencyCNN(variant).to(device)
            parameters = sum(p.numel() for p in model.parameters())
            run_config = {**config, 'variant': variant, 'seed': seed, 'parameters': parameters, 'architecture': str(model)}
            save_json(folder / 'config.json', run_config)
            loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(seed), num_workers=0)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            best_loss, best_epoch, stale = float('inf'), 0, 0
            history = []
            for epoch in range(1, args.epochs + 1):
                begin = time.perf_counter()
                train_loss, train_accuracy = epoch_pass(model, loader, device, optimizer)
                val_loss, val_accuracy = epoch_pass(model, val_loader, device)
                row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_accuracy,
                           validation_loss=val_loss, validation_accuracy=val_accuracy, seconds=time.perf_counter() - begin)
                history.append(row)
                write_csv(folder / 'history.csv', history)
                if val_loss < best_loss:
                    best_loss, best_epoch, stale = val_loss, epoch, 0
                    torch.save(dict(model_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                                    variant=variant, seed=seed, epoch=epoch, validation_loss=val_loss, config=run_config), folder / 'best.pt')
                else:
                    stale += 1
                print(f'{variant} seed {seed} epoch {epoch:02d}/{args.epochs}: train={train_accuracy:.2%}, val={val_accuracy:.2%}, val loss={val_loss:.4f}, {row["seconds"]:.1f}s', flush=True)
                save_json(output / 'progress.json', dict(status='training', variant=variant, seed=seed, epoch=epoch,
                                                        best_epoch=best_epoch, best_validation_loss=best_loss))
                if stale >= args.patience:
                    print(f'Early stopping {variant} seed {seed}; selected epoch {best_epoch}', flush=True)
                    break
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            assert checkpoint['epoch'] == min(history, key=lambda r: r['validation_loss'])['epoch']
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            pred = predict(model, val_images, val_spectrum, device, args.batch_size)
            result = metrics(labels.numpy(), pred)
            save_json(folder / 'validation_metrics.json', {**result, 'best_epoch': best_epoch, 'best_validation_loss': best_loss,
                                                        'epochs_completed': len(history), 'parameters': parameters, 'partition': 'validation'})
            np.savez_compressed(folder / 'clean_predictions.npz', predictions=pred, labels=labels.numpy(), original_train_indices=indices)
            training_plot(history, best_epoch, f'{variant} - seed {seed} - validation only', folder / 'training_curves.png')
            model_runs.append(dict(variant=variant, seed=seed, folder=folder, parameters=parameters))
            del optimizer, model

    # Corruptions always start from original validation pixels, before both branches.
    rows, predictions = [], {}
    for condition in config['conditions']:
        name = condition['name']
        if name == 'original':
            images, spectrum = val_images, val_spectrum
        else:
            pixels = np.stack([np.asarray(corruptions.degrade(Image.fromarray(v.numpy().transpose(1, 2, 0)), condition)).transpose(2, 0, 1) for v in val_images])
            images = torch.from_numpy(pixels)
            spectrum = spectrum_from_uint8(images)
        for run in model_runs:
            variant, seed, folder = run['variant'], run['seed'], run['folder']
            model = SpatialFrequencyCNN(variant).to(device)
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            pred = predict(model, images, spectrum, device, args.batch_size)
            if name == 'original':
                assert np.array_equal(pred, np.load(folder / 'clean_predictions.npz')['predictions'])
            predictions[f'{variant}__seed{seed}__{name}'] = pred
            result = metrics(labels.numpy(), pred)
            rows.append(dict(model=variant, seed=seed, condition=name, family=condition['family'], strength=condition['strength'], **result))
            print(f'{variant} seed {seed} {name}: accuracy={result["accuracy"]:.2%}, F1={result["macro_f1"]:.4f}', flush=True)
            del model
        save_json(output / 'progress.json', dict(status='robustness_evaluation', condition=name))
    for model in ['cnn', 'mobilenet']:
        for condition in config['conditions']:
            name = condition['name']
            pred = baselines[f'{model}__{name}']
            predictions[f'{model}__seed42__{name}'] = pred
            rows.append(dict(model=model, seed=42, condition=name, family=condition['family'], strength=condition['strength'], **metrics(labels.numpy(), pred)))
    np.savez_compressed(output / 'paired_validation_predictions.npz', labels=labels.numpy(), original_train_indices=indices, **predictions)
    save_json(output / 'condition_metrics.json', rows)
    write_csv(output / 'condition_metrics.csv', [{k: v for k, v in r.items() if k != 'confusion_matrix'} for r in rows])
    summaries = []
    for model, seed in dict.fromkeys((r['model'], r['seed']) for r in rows):
        selected = [r for r in rows if r['model'] == model and r['seed'] == seed]
        clean = next(r for r in selected if r['condition'] == 'original')
        summaries.append(dict(model=model, seed=seed, clean_accuracy=clean['accuracy'], clean_macro_f1=clean['macro_f1'],
                              mean_macro_f1_all_conditions=float(np.mean([r['macro_f1'] for r in selected])),
                              worst_fake_recall=min(r['fake_recall'] for r in selected)))
    write_csv(output / 'model_summary.csv', summaries)
    variability = []
    for model in args.variants:
        selected = [r for r in summaries if r['model'] == model]
        row = dict(model=model, seeds=len(selected))
        for field in ['clean_accuracy', 'mean_macro_f1_all_conditions', 'worst_fake_recall']:
            values = [r[field] for r in selected]
            row[field + '_mean'] = float(np.mean(values))
            row[field + '_sample_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        variability.append(row)
    write_csv(output / 'seed_variability.csv', variability)
    comparison_plot(rows, config['conditions'], output / 'robustness_comparison.png')
    comparisons = []
    if 'rgb_frequency' in args.variants:
        for reference in ['mobilenet'] + (['rgb_only'] if 'rgb_only' in args.variants else []):
            pair = np.stack([np.stack([predictions[f'{m}__seed42__{c["name"]}'] for c in config['conditions']], axis=-1)
                             for m in [reference, 'rgb_frequency']], axis=1)
            point, draws = paired_score_bootstrap(labels.numpy(), pair)
            ci = np.quantile(draws[:, 0], [.025, .975, .0125, .9875])
            comparisons.append(dict(model='rgb_frequency', reference=reference, seed=42, mean_macro_f1_difference=float(point[0]),
                                    ci95_low=float(ci[0]), ci95_high=float(ci[1]), bonferroni_two_low=float(ci[2]), bonferroni_two_high=float(ci[3])))
        write_csv(output / 'exploratory_score_intervals.csv', comparisons)
    report = ['# Custom RGB/frequency CNN - exploratory validation results', '',
              'Both models were trained from random weights on the same cleaned CIFAKE rows. All learned parameters were updated; no pretrained fine-tuning, training augmentation, or paired-consistency loss was used.', '',
              '| Model | Seed | Clean accuracy | Clean macro F1 | Mean macro F1, 7 conditions | Worst FAKE recall |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in summaries:
        report.append(f'| {r["model"]} | {r["seed"]} | {r["clean_accuracy"]:.2%} | {r["clean_macro_f1"]:.4f} | {r["mean_macro_f1_all_conditions"]:.4f} | {r["worst_fake_recall"]:.2%} |')
    report += ['', 'The primary seed is 42; all classifier and backbone weights vary across new-model seeds. Sample SD is reported in seed_variability.csv. Original CNN/MobileNet references are single-seed pipelines with different capacities and training budgets. The RGB-only ablation has fewer parameters than fusion, so a gain alone does not isolate frequency information from added capacity.', '',
               'Checkpoint selection uses only original-image validation loss. JPEG and Gaussian blur are applied separately at native 32x32; the spectrum is recomputed after corruption. These are exploratory results because the original test was already examined in the earlier study. No test images were loaded or evaluated.', '',
               'Paired percentile intervals in exploratory_score_intervals.csv use 10,000 common image-row resamples across all seven conditions, seed 42, and differences in raw macro-F1 units. They condition on selected checkpoints, exclude training/selection uncertainty, and are not independent confirmatory evidence. Bonferroni intervals allow for the two specified comparisons.', '',
               f'Run: `{output.relative_to(ROOT)}`. See each variant/seed folder for selected epochs, losses, checkpoints, training curves and parameter counts. No claim of research novelty or guaranteed improvement is made.']
    (output / 'REPORT.md').write_text('\n'.join(report) + '\n')
    for path, expected in preservation.items():
        assert digest(path) == expected, f'Protected original changed: {path}'
    save_json(output / 'verification.json', dict(protected_originals_unchanged=True, clean_indices_sha256=digest(DATA / 'split_indices_clean.npz'),
              validation_rows=len(labels), class_counts=np.bincount(labels.numpy(), minlength=2).tolist(),
              checkpoint_clean_predictions_reproduced=True, no_test_images_loaded_or_evaluated=True,
              checkpoints={str(r['folder'].relative_to(output) / 'best.pt'): digest(r['folder'] / 'best.pt') for r in model_runs}))
    save_json(output / 'progress.json', dict(status='complete', variants=args.variants, seeds=args.seeds))
    save_json(RESULTS / 'custom_architecture/latest_run.json', dict(run_directory=str(output)))
    print('\n'.join(report), flush=True)


if __name__ == '__main__':
    main()
