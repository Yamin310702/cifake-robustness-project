"""Frozen-checkpoint transfer evaluation on synthetic motion and defocus blur."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from common import ROOT, RESULTS, SOURCE, DATA, save_json
from optical_blurs import CONDITIONS, apply_blur, kernel
from spatial_frequency_cnn import SpatialFrequencyCNN, spectrum_from_uint8, prepare_inputs
from mobilenet_transfer import build_model, extract_batch
from extension_statistics import paired_score_bootstrap
from test_statistics import write_csv
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def statistics(y, p):
    recalls = recall_score(y, p, labels=[0, 1], average=None, zero_division=0)
    return dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, labels=[0, 1], average='macro'),
                fake_recall=float(recalls[0]), real_recall=float(recalls[1]), predicted_real_fraction=float(np.mean(p == 1)),
                confusion_matrix=confusion_matrix(y, p, labels=[0, 1]).tolist())


def examples(images, labels, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen = [CONDITIONS[0]] + [c for c in CONDITIONS if c['family'] == 'motion' and c['strength'] == 5] + [c for c in CONDITIONS if c['family'] == 'defocus']
    selected = images[[int(np.flatnonzero(labels == i)[0]) for i in [0, 1]]]
    fig, axes = plt.subplots(2, len(chosen), figsize=(13, 4))
    for col, c in enumerate(chosen):
        altered = apply_blur(selected, c)
        for row in range(2):
            axes[row, col].imshow(altered[row].transpose(1, 2, 0), interpolation='nearest')
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            axes[row, col].set_title(c['name'], fontsize=9)
    axes[0, 0].set_ylabel('FAKE'); axes[1, 0].set_ylabel('REAL')
    fig.suptitle('Fixed native-32x32 examples - synthetic operators, not matched severities')
    fig.tight_layout(); fig.savefig(output, dpi=170); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    source = json.loads(SOURCE.read_text())
    cleanup = json.loads((RESULTS / 'cleanup_summary.json').read_text())
    assert cleanup['source'] == source and not any(cleanup['unique_hash_overlaps_between_splits'].values())
    assert digest(DATA / 'split_indices_clean.npz') == cleanup['clean_indices_sha256']
    indices = np.load(DATA / 'split_indices_clean.npz')['val_idx']
    original = load_dataset(source['repository'], revision=source['revision'], split='train')
    assert original._fingerprint == source['splits']['train']['fingerprint']
    assert original.features['label'].names == ['FAKE', 'REAL']
    selected = original.select(indices.tolist())
    images = np.stack([np.asarray(r['image']).transpose(2, 0, 1) for r in selected])
    labels = np.array(selected['label'])
    assert images.shape == (9766, 3, 32, 32) and images.dtype == np.uint8
    assert np.array_equal(np.bincount(labels), [4766, 5000])
    if args.preview_only:
        folder = ROOT / 'tmp/motion_defocus'
        folder.mkdir(parents=True, exist_ok=True)
        examples(images, labels, folder / 'examples.png')
        save_json(folder / 'kernels.json', {c['name']: kernel(c).tolist() for c in CONDITIONS})
        print('Preview:', folder / 'examples.png', flush=True)
        return
    device = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    adaptation = Path(json.loads((RESULTS / 'blur_adaptation/latest_run.json').read_text())['run_directory'])
    ac = json.loads((adaptation / 'config.json').read_text())
    custom_run = Path(ac['source_run'])
    baseline = Path(ac['baseline_robustness_run'])
    bc = json.loads((baseline / 'config.json').read_text())
    assert ac['source'] == source and ac['clean_indices_sha256'] == cleanup['clean_indices_sha256']
    archive = np.load(adaptation / 'paired_validation_predictions.npz', allow_pickle=False)
    for key, value in [('labels', labels), ('original_train_indices', indices)]:
        assert np.array_equal(archive[key], value)
    checkpoints = []
    for name in ['source_original', 'blur_ce', 'blur_consistency']:
        for seed in [42, 43, 44]:
            path = (custom_run / 'rgb_frequency' if name == 'source_original' else adaptation / name) / f'seed_{seed}/best.pt'
            checkpoints.append(dict(model=name, seed=seed, path=str(path), sha256=digest(path)))
    mobile = bc['checkpoints']['mobilenet']
    assert digest(mobile['path']) == mobile['sha256']
    checkpoints.append(dict(model='mobilenet', seed=42, **mobile))
    paths = [Path(c['path']) for c in checkpoints] + [SOURCE, DATA / 'split_indices_clean.npz', ROOT / 'protocols/final_test_protocol.json',
             ROOT / 'output/pdf/CIFAKE_Final_Project_Report.pdf', adaptation / 'paired_validation_predictions.npz']
    paths += list((ROOT / 'docs').glob('*.md')) + list((RESULTS / 'summary').glob('*')) + list((RESULTS / 'figures').glob('*'))
    paths += [RESULTS / name / 'latest_run.json' for name in ['cnn', 'mobilenet', 'robustness', 'test', 'model_extension', 'custom_architecture', 'blur_adaptation']]
    test_pointer = RESULTS / 'test/latest_run.json'
    if test_pointer.exists():
        test_run = Path(json.loads(test_pointer.read_text())['run_directory'])
        paths += [test_run / 'metrics.json', test_run / 'paired_predictions.npz']
    protected = {str(p): digest(p) for p in paths if p.is_file()}
    output = RESULTS / 'motion_defocus' / datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    config = dict(device=device, batch_size=args.batch_size, checkpoints=checkpoints, conditions=CONDITIONS,
                  source=source, clean_indices_sha256=cleanup['clean_indices_sha256'], adaptation_run=str(adaptation),
                  inference_only=True, new_test_evaluation=False, primary_seed=42, validation_rows=len(labels),
                  operator='See optical_blurs.py: normalized line/disk PSFs; reflect padding; float32 convolution; rint/clip uint8; native resolution',
                  scope='Exploratory transfer to new synthetic blur families; validation images previously used for development; not independent held-out evidence',
                  protected_before_sha256=protected, versions={n: importlib.metadata.version(n) for n in ['torch','torchvision','numpy','scipy','Pillow','datasets','scikit-learn']})
    save_json(output / 'config.json', config)
    save_json(output / 'kernels.json', {c['name']: kernel(c).tolist() for c in CONDITIONS})
    for name in ['18_motion_defocus_validation.py','optical_blurs.py','spatial_frequency_cnn.py','mobilenet_transfer.py','common.py','extension_statistics.py','test_statistics.py']:
        shutil.copyfile(ROOT / 'src' / name, output / name)
    shutil.copyfile(ROOT / 'docs/MOTION_DEFOCUS_PLAN.md', output / 'MOTION_DEFOCUS_PLAN.md')
    examples(images, labels, output / 'examples.png')
    models = {}
    for c in checkpoints:
        model = build_model(pretrained=False) if c['model'] == 'mobilenet' else SpatialFrequencyCNN('rgb_frequency')
        model.load_state_dict(torch.load(c['path'], map_location='cpu', weights_only=True)['model_state_dict'], strict=True)
        models[c['model'], c['seed']] = model.to(device).eval()
    predictions, rows = {}, []
    print('Motion/defocus evaluation:', output, flush=True)
    for condition in CONDITIONS:
        altered = torch.from_numpy(apply_blur(images, condition))
        spectrum = spectrum_from_uint8(altered)
        for (name, seed), model in models.items():
            chunks = []
            with torch.inference_mode():
                for begin in range(0, len(labels), args.batch_size):
                    raw = altered[begin:begin+args.batch_size]
                    if name == 'mobilenet':
                        logits = model.classifier(extract_batch(model, raw, device))
                    else:
                        rgb, freq = prepare_inputs(raw, device, spectrum[begin:begin+args.batch_size])
                        logits = model(rgb, freq)
                    chunks.append(logits.argmax(1).cpu().numpy())
            p = np.concatenate(chunks)
            key = f'{name}__seed{seed}__{condition["name"]}'
            predictions[key] = p
            clean = archive[f'{name}__seed{seed}__original']
            if condition['family'] == 'original':
                assert np.array_equal(p, clean), f'Clean prediction drift: {key}'
            result = statistics(labels, p)
            rows.append(dict(model=name, seed=seed, **condition, **result,
                             correct_to_incorrect=int(np.sum((clean == labels) & (p != labels))),
                             incorrect_to_correct=int(np.sum((clean != labels) & (p == labels)))))
            print(f'{key}: accuracy={result["accuracy"]:.2%}, F1={result["macro_f1"]:.4f}', flush=True)
        save_json(output / 'progress.json', dict(status='evaluating', condition=condition['name']))
        save_json(output / 'metrics.json', rows)
        np.savez_compressed(output / 'paired_predictions.npz', labels=labels, original_train_indices=indices, **predictions)
    # Independent recomputation of saved classification metrics and row identities.
    saved = np.load(output / 'paired_predictions.npz', allow_pickle=False)
    for r in rows:
        fresh = statistics(saved['labels'], saved[f'{r["model"]}__seed{r["seed"]}__{r["name"]}'])
        assert fresh == {k:r[k] for k in fresh}
    fields = ['model','seed','name','family','strength','angle','accuracy','macro_f1','fake_recall','real_recall','predicted_real_fraction','correct_to_incorrect','incorrect_to_correct']
    write_csv(output / 'condition_metrics.csv', [{k:r.get(k,'') for k in fields} for r in rows])
    summary = []
    for name, seed in models:
        for family in ['motion','defocus']:
            subset = [r for r in rows if r['model']==name and r['seed']==seed and r['family']==family]
            summary.append(dict(model=name,seed=seed,family=family,mean_accuracy=float(np.mean([r['accuracy'] for r in subset])),
                                mean_macro_f1=float(np.mean([r['macro_f1'] for r in subset])),worst_fake_recall=min(r['fake_recall'] for r in subset)))
    write_csv(output / 'family_summary.csv', summary)
    intervals, draws_saved = [], {}
    for family in ['motion','defocus']:
        conditions = [c['name'] for c in CONDITIONS if c['family']==family]
        names = ['source_original','blur_ce','blur_consistency']
        matrix = np.stack([np.stack([predictions[f'{m}__seed42__{c}'] for c in conditions],axis=-1) for m in names],axis=1)
        points, draws = paired_score_bootstrap(labels,matrix)
        for name, ref, point, sample in [('blur_ce','source_original',points[0],draws[:,0]),('blur_consistency','blur_ce',points[1]-points[0],draws[:,1]-draws[:,0]),('blur_consistency','source_original',points[1],draws[:,1])]:
            ci = np.quantile(sample,[.025,.975,.05/12,1-.05/12])
            intervals.append(dict(family=family,model=name,reference=ref,difference=float(point),ci95_low=float(ci[0]),ci95_high=float(ci[1]),bonferroni_six_low=float(ci[2]),bonferroni_six_high=float(ci[3])))
            draws_saved[f'{family}__{name}__minus__{ref}']=sample
    write_csv(output / 'paired_intervals.csv',intervals)
    np.savez_compressed(output / 'bootstrap_samples.npz',**draws_saved)
    for p,h in protected.items():
        assert digest(p)==h,p
    save_json(output / 'verification.json',dict(all_clean_predictions_reproduced=True,metric_rows_recomputed=len(rows),all_protected_files_unchanged=True,no_retraining=True,no_test_images_loaded=True))
    save_json(output / 'progress.json',dict(status='complete'))
    save_json(RESULTS / 'motion_defocus/latest_run.json',dict(run_directory=str(output)))
    print('Completed:',output,flush=True)


if __name__=='__main__':
    main()
