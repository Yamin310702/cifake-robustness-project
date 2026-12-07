"""Publish auditable result bundles without dataset caches or model weights.

Publish pre-proposal work plus the source, training and evaluation runs required
by RQ1/RQ2. Out-of-scope local studies remain on disk but are not bundled.
Only existing output files are copied. This does not train or evaluate models.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUTPUT = RESULTS / 'experiments'
ALLOWED = {'.json', '.csv', '.npz', '.png', '.md', '.log', '.txt', '.py', '.pdf', '.sha256'}
STAGES = ['cnn', 'mobilenet', 'robustness', 'analysis', 'model_extension',
          'custom_architecture', 'blur_adaptation', 'motion_defocus',
          'combined_degradation', 'research_questions']
PROPOSAL_CUTOFF = '20261022'
SCOPES = {**{s:'pre-proposal' for s in ['cnn','mobilenet','robustness','analysis']},
          'model_extension':'RQ1 source models', 'custom_architecture':'RQ1 custom model / RQ2 source',
          'blur_adaptation':'RQ2 training', 'motion_defocus':'RQ1/RQ2 evaluation conditions',
          'combined_degradation':'RQ1/RQ2 evaluation conditions', 'research_questions':'RQ1/RQ2 consolidated results'}
TOKEN = re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')


def json_file(path):
    return json.loads(path.read_text())


def eligible(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file()
                  and p.suffix in ALLOWED and '__pycache__' not in p.parts
                  and not p.is_symlink())


def bundle(filename, files):
    """Fixed ZIP metadata and per-member digests make the package reproducible."""
    destination = OUTPUT / filename
    temporary = destination.with_suffix('.zip.partial')
    members = {}
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in files:
            path.resolve().relative_to(ROOT)
            content = path.read_bytes()
            if len(content) > 50_000_000:
                raise ValueError(f'Unexpectedly large result file: {path.relative_to(ROOT)}')
            if path.suffix in {'.json', '.csv', '.md', '.log', '.txt', '.py'} and TOKEN.search(content):
                raise ValueError(f'Credential-like content requires review: {path.relative_to(ROOT)}')
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
            members[name] = dict(sha256=sha256(content).hexdigest(), bytes=len(content))
    temporary.replace(destination)
    # Read every saved member back and verify against its original bytes.
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'ZIP integrity failure: {filename}')
        for name, metadata in members.items():
            if sha256(archive.read(name)).hexdigest() != metadata['sha256']:
                raise ValueError(f'Archive member mismatch: {filename}/{name}')
    return dict(archive=filename, sha256=sha256(destination.read_bytes()).hexdigest(),
                bytes=destination.stat().st_size, file_count=len(members), members=members)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    entries = []
    prep = [(str(p.relative_to(RESULTS)), p) for p in sorted(RESULTS.glob('*.json')) if p.name!='test_preflight.json']
    prep += [(str(p.relative_to(RESULTS)), p) for p in eligible(RESULTS/'logs') if not p.name.startswith('11_')]
    entries.append(dict(stage='preparation_and_execution_logs', scope='pre-proposal + RQ1/RQ2 execution logs', run='snapshot', latest=True,
                        status='archived reports and execution logs',
                        **bundle('preparation_and_execution_logs.zip', prep)))
    for stage in STAGES:
        directory = RESULTS / stage
        if not directory.exists():
            continue
        pointer = directory / 'latest_run.json'
        latest = Path(json_file(pointer)['run_directory']).resolve() if pointer.exists() else None
        for run in sorted(directory.iterdir()):
            if not run.is_dir() or not (run/'config.json').exists():
                continue
            # Retain historical pre-proposal runs, but only the selected later
            # source run for each research-question stage.
            if run.resolve()!=latest and run.name[:8]>=PROPOSAL_CUTOFF:
                continue
            progress = json_file(run/'progress.json') if (run/'progress.json').exists() else {}
            config = json_file(run/'config.json')
            if progress.get('status') not in ['complete', None] or config.get('smoke_test'):
                continue
            files = [(str(p.relative_to(run)), p) for p in eligible(run)]
            entries.append(dict(stage=stage, scope=SCOPES[stage], run=run.name, latest=run.resolve()==latest,
                                status=progress.get('status', 'archived analysis'),
                                **bundle(f'{stage}__{run.name}.zip', files)))
    manifest = dict(schema_version=2, publication_scope='Pre-proposal experiments and RQ1/RQ2 only',
                    proposal_phase_cutoff='2026-10-22', source=json_file(RESULTS/'dataset_source.json'),
                    clean_indices_sha256=sha256((ROOT/'data/split_indices_clean.npz').read_bytes()).hexdigest(),
                    exclusions=['dataset image downloads', 'model weights and tensor feature caches',
                                'virtual environments', 'temporary files', 'incomplete or smoke runs',
                                'separate post-proposal held-out test study', 'superseded post-proposal run archives'],
                    archives=entries)
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    readme = ('# Experiment and result archives\n\n'
              'These bundles contain only pre-proposal work and the source/training/evaluation runs '
              'that support RQ1 and RQ2. Historical pre-proposal CNN runs are retained; '
              'superseded post-proposal archives and the separate November held-out test study '
              'are outside this publication scope. Local originals remain on disk. The `latest` '
              'column identifies the selected runs. Headline research-question '
              'comparisons are in [RESEARCH_QUESTIONS_RESULTS.md](../../docs/RESEARCH_QUESTIONS_RESULTS.md).\n\n'
              'Included where available: configuration and source snapshots, training histories, '
              'selected-epoch metrics, per-condition results, paired row-level predictions, bootstrap '
              'samples/intervals, figures, reports, integrity checks and execution/recovery logs. '
              'Earlier pre-proposal runs are provenance records, not extra independent replications '
              'of the headline comparison. The analysis bundle has no training completion flag.\n\n'
              'Dataset downloads, model weights, extracted tensor feature caches, virtual environments '
              'and temporary/smoke runs are excluded. CIFAKE images must be downloaded from the '
              'pinned source; weights must be regenerated or supplied separately. Embedded example '
              'figures are diagnostic plots, not a redistribution of the dataset.\n\n'
              '| Phase | Scope | Run | Latest | Files | Download size | Archive |\n'
              '| --- | --- | --- | --- | ---: | ---: | --- |\n')
    for e in entries:
        readme += f'| {e["stage"]} | {e["scope"]} | {e["run"]} | {"yes" if e["latest"] else "historical pre-proposal"} | {e["file_count"]} | {e["bytes"]/1024/1024:.2f} MiB | [ZIP]({e["archive"]}) |\n'
    readme += ('\n## Integrity and reproduction\n\n'
               '[manifest.json](manifest.json) records SHA-256 digests for every ZIP and every '
               'member. ZIP metadata is fixed so packaging the same inputs yields the same bytes. '
               'To verify a downloaded ZIP on macOS, run `shasum -a 256 <archive.zip>` and compare '
               'with its manifest entry.\n\n'
               'Run `python scripts/package_experiment_results.py` to rebuild the bundles from '
               'local results. This requires the original timestamped run folders; a fresh clone '
               'contains these ZIP archives and the curated results, rather than unpacked run trees. '
               'Use the root README to regenerate training/evaluation outputs.\n\n'
               'Saved configurations and code snapshots retain original author-machine paths '
               'and software versions for provenance. They are not a portable checkpoint install '
               'or a promise of bit-for-bit results on a different device. Paired predictions and '
               'bootstrap samples can be inspected without dataset images or checkpoint weights; '
               'NPZ archives contain numeric arrays and can be read with `numpy.load(..., allow_pickle=False)`.\n\n'
               'Motion/defocus and blur→JPEG bundles are retained because those are explicit '
               'RQ1/RQ2 evaluation conditions. Custom-model training and its RGB-only construction '
               'control support RQ1; Gaussian adaptation and its clean-continuation control support '
               'RQ2. They are not additional research questions.\n\n'
               'The historical held-out study was already examined, but its results are outside '
               'this repository snapshot. RQ1/RQ2 remain exploratory validation analyses; removing '
               'an old publication artifact does not restore an unseen test set. The pre-proposal '
               'locked protocol remains as a historical planning document.\n')
    (OUTPUT/'README.md').write_text(readme)
    print(f'Verified {len(entries)} archives, {sum(e["file_count"] for e in entries)} files, '
          f'{sum(e["bytes"] for e in entries)/1024/1024:.2f} MiB')


if __name__ == '__main__':
    main()
