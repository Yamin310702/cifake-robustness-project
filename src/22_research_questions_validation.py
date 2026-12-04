"""Complete the five-pipeline comparison and matched custom-CNN regime study."""
import argparse
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo
from common import ROOT, RESULTS, DATA, SOURCE, save_json
from cnn_baseline import BaselineCNN
from extended_models import FrozenTransferModel
from mobilenet_transfer import build_model, extract_batch
from spatial_frequency_cnn import SpatialFrequencyCNN, spectrum_from_uint8, prepare_inputs
from research_comparison import CONDITIONS, pixels_for
from test_statistics import write_csv
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_predictions(path, **arrays):
    """Keep the previous completed archive readable if a run is interrupted."""
    temporary=path.with_name(path.name+'.partial')
    with temporary.open('wb') as file:
        np.savez_compressed(file,**arrays)
    temporary.replace(path)


def metrics(y, p):
    recalls = recall_score(y,p,labels=[0,1],average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)), macro_f1=float(f1_score(y,p,labels=[0,1],average='macro')),
                fake_recall=float(recalls[0]),real_recall=float(recalls[1]),predicted_real_fraction=float(np.mean(p==1)),
                confusion_matrix=confusion_matrix(y,p,labels=[0,1]).tolist())


def infer_bundle(bundle, pixels, device, batch_size):
    name, model, heads = bundle
    result = {s: [] for s in heads}
    raw = torch.from_numpy(np.ascontiguousarray(pixels))
    spectrum = spectrum_from_uint8(raw) if name in ['source_original','blur_ce','blur_consistency'] else None
    with torch.inference_mode():
        for begin in range(0,len(raw),batch_size):
            x = raw[begin:begin+batch_size]
            if name in ['resnet18','efficientnet_b0']:
                # Match the original extension's feature-extraction path. Tiny
                # frozen heads run on CPU after one feature transfer per batch.
                features = model.extract(x,device).cpu()
                outputs = {s:h(features) for s,h in heads.items()}
            elif name == 'mobilenet':
                outputs = {42:model.classifier(extract_batch(model,x,device))}
            elif name == 'cnn':
                outputs = {42:model(x.to(device=device,dtype=torch.float32)/127.5-1)}
            else:
                rgb,freq = prepare_inputs(x,device,spectrum[begin:begin+batch_size])
                outputs = {s:h(rgb,freq) for s,h in heads.items()}
            # One device-to-host synchronization per batch, shared by all heads.
            seed_order=list(outputs)
            values=torch.stack([outputs[s].argmax(1) for s in seed_order]).cpu().numpy()
            for i,seed in enumerate(seed_order):
                result[seed].append(values[i])
    return {s:np.concatenate(chunks) for s,chunks in result.items()}


def make_bundle(name, records, device):
    states = {r['seed']:torch.load(r['path'],map_location='cpu',weights_only=True)['model_state_dict'] for r in records}
    if name in ['resnet18','efficientnet_b0']:
        model = FrozenTransferModel(name,pretrained=False)
        model.load_state_dict(states[42],strict=True)
        heads = {}
        for seed,state in states.items():
            assert all(torch.equal(v,state[k]) for k,v in states[42].items() if not k.startswith('head.')), 'Different frozen features'
            h = deepcopy(model.head)
            h.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')},strict=True)
            heads[seed] = h.cpu().eval()
        return name,model.to(device).eval(),heads
    if name in ['cnn','mobilenet']:
        model = BaselineCNN() if name=='cnn' else build_model(pretrained=False)
        model.load_state_dict(states[42],strict=True)
        return name,model.to(device).eval(),{42:None}
    models = {}
    for seed,state in states.items():
        m = SpatialFrequencyCNN('rgb_frequency');m.load_state_dict(state,strict=True)
        models[seed] = m.to(device).eval()
    return name,None,models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--resume',type=Path,help='Resume an interrupted run, re-auditing saved prediction arrays')
    args = parser.parse_args()
    if args.batch_size<1:parser.error('Positive batch size required')
    device = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True,warn_only=True)
    source, cleanup = read_json(SOURCE),read_json(RESULTS/'cleanup_summary.json')
    assert source==cleanup['source'] and not any(cleanup['unique_hash_overlaps_between_splits'].values())
    assert digest(DATA/'split_indices_clean.npz')==cleanup['clean_indices_sha256']
    idx = np.load(DATA/'split_indices_clean.npz',allow_pickle=False)['val_idx']
    names = ['robustness','model_extension','custom_architecture','blur_adaptation','motion_defocus','combined_degradation']
    runs = {n:Path(read_json(RESULTS/n/'latest_run.json')['run_directory']) for n in names}
    configs = {n:read_json(p/'config.json') for n,p in runs.items()}
    for c in configs.values():
        assert c['source']==source and c['clean_indices_sha256']==cleanup['clean_indices_sha256']
    assert Path(configs['blur_adaptation']['source_run'])==runs['custom_architecture']
    assert Path(configs['combined_degradation']['adaptation_run'])==runs['blur_adaptation']
    dataset = load_dataset(source['repository'],revision=source['revision'],split='train')
    assert dataset._fingerprint==source['splits']['train']['fingerprint'] and dataset.features['label'].names==['FAKE','REAL']
    selected = dataset.select(idx.tolist())
    images = np.stack([np.asarray(r['image']).transpose(2,0,1) for r in selected])
    labels = np.array(selected['label'])
    assert images.shape==(9766,3,32,32) and images.dtype==np.uint8 and np.array_equal(np.bincount(labels),[4766,5000])
    records = [dict(model=n,seed=42,**configs['robustness']['checkpoints'][n]) for n in ['cnn','mobilenet']]
    for n in ['resnet18','efficientnet_b0']:
        for seed in [42,43,44]:
            path = runs['model_extension']/n/f'seed_{seed}/best.pt'
            records.append(dict(model=n,seed=seed,path=str(path),sha256=digest(path)))
    for n in ['source_original','blur_ce','blur_consistency']:
        for seed in [42,43,44]:
            base = runs['custom_architecture']/'rgb_frequency' if n=='source_original' else runs['blur_adaptation']/n
            path = base/f'seed_{seed}/best.pt'
            records.append(dict(model=n,seed=seed,path=str(path),sha256=digest(path)))
    for r in records:
        assert digest(r['path'])==r['sha256']
        c = torch.load(r['path'],map_location='cpu',weights_only=True)['config']
        assert c['source']==source and c['clean_indices_sha256']==cleanup['clean_indices_sha256']
    # Prior archives and reports are read-only, including earlier test artifacts.
    protected_paths = [SOURCE,DATA/'split_indices_clean.npz',RESULTS/'cleanup_summary.json',ROOT/'protocols/final_test_protocol.json',ROOT/'output/pdf/CIFAKE_Final_Project_Report.pdf']
    protected_paths += [Path(r['path']) for r in records]
    for p in runs.values():protected_paths += list(p.glob('*.npz'))+list(p.glob('*.json'))
    protected_paths += list((ROOT/'docs').glob('*.md'))+list((RESULTS/'summary').glob('*'))+list((RESULTS/'figures').glob('*'))
    if (RESULTS/'test/latest_run.json').exists():
        test = Path(read_json(RESULTS/'test/latest_run.json')['run_directory'])
        protected_paths += [test/'paired_predictions.npz',test/'metrics.json']
    protected = {str(p):digest(p) for p in protected_paths if p.is_file()
                 and not p.name.startswith('research_questions_') and p.name!='RESEARCH_QUESTIONS_RESULTS.md'}
    output = args.resume.resolve() if args.resume else RESULTS/'research_questions'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    if not args.resume:output.mkdir(parents=True,exist_ok=False)
    config = dict(device=device,batch_size=args.batch_size,source=source,clean_indices_sha256=cleanup['clean_indices_sha256'],
                  validation_rows=len(labels),conditions=CONDITIONS,checkpoints=records,runs={n:str(p) for n,p in runs.items()},
                  primary_seed=42,no_retraining=True,no_test_images_loaded=True,protected_before_sha256=protected,
                  versions={p:importlib.metadata.version(p) for p in ['torch','torchvision','numpy','Pillow','datasets','scipy','scikit-learn']},
                  scope='Exploratory paired validation comparison of saved pipelines; unequal training/preprocessing; not a new held-out experiment')
    if args.resume:
        original_config=read_json(output/'config.json')
        for field in ['source','clean_indices_sha256','checkpoints','conditions','runs']:
            assert original_config[field]==config[field],f'Resume input differs: {field}'
        for p,h in original_config['protected_before_sha256'].items():assert digest(p)==h,p
        protected=original_config['protected_before_sha256']
        config=original_config
        save_json(output/'resume.json',dict(resumed_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),device=device,batch_size=args.batch_size,
                                          frozen_transfer_heads_device='cpu',
                                          script_sha256=digest(ROOT/'src/22_research_questions_validation.py')))
    else:save_json(output/'config.json',config)
    for n in ['22_research_questions_validation.py','research_comparison.py','combined_degradations.py','optical_blurs.py','cnn_baseline.py','mobilenet_transfer.py','extended_models.py','spatial_frequency_cnn.py','common.py']:
        target=output/(('resumed_' if args.resume else '')+n)
        shutil.copyfile(ROOT/'src'/n,target)
    shutil.copyfile(ROOT/'docs/RESEARCH_QUESTIONS_PLAN.md',output/'PLAN.md')
    valid = {(r['model'],r['seed']) for r in records}
    predictions, origins = {},{}
    allowed = {c['name'] for c in CONDITIONS}
    for n in names:
        path = runs[n]/('paired_predictions.npz' if n in ['robustness','motion_defocus','combined_degradation'] else 'paired_validation_predictions.npz')
        a = np.load(path,allow_pickle=False)
        assert np.array_equal(a['labels'],labels) and np.array_equal(a['original_train_indices'],idx)
        for key in a.files:
            parts = key.split('__')
            if len(parts)<2:continue
            if parts[1].startswith('seed'):
                model,seed,condition = parts[0],int(parts[1][4:]),'__'.join(parts[2:])
            else:model,seed,condition=parts[0],42,'__'.join(parts[1:])
            if model=='rgb_frequency':model='source_original'
            if (model,seed) not in valid or condition not in allowed:continue
            canonical = f'{model}__seed{seed}__{condition}'
            p = a[key]
            assert p.shape==labels.shape and np.isin(p,[0,1]).all()
            if canonical in predictions:assert np.array_equal(predictions[canonical],p),f'Cached disagreement: {canonical}'
            predictions[canonical]=p.copy();origins.setdefault(canonical,dict(kind='reused',archive=str(path),key=key))
    if args.resume:
        saved=np.load(output/'paired_predictions.npz',allow_pickle=False)
        assert np.array_equal(saved['labels'],labels) and np.array_equal(saved['original_train_indices'],idx)
        previous_origins=read_json(output/'prediction_provenance.json') if (output/'prediction_provenance.json').exists() else {}
        for key in saved.files:
            if '__' not in key:continue
            if key in predictions:assert np.array_equal(predictions[key],saved[key]),f'Resumed cache differs: {key}'
            else:origins[key]=previous_origins.get(key,dict(kind='resumed_fresh'))
            predictions[key]=saved[key].copy()
    print('Research comparison run:',output,'device:',device,flush=True)
    probe = np.concatenate([np.flatnonzero(labels==i)[:16] for i in [0,1]])
    audit=read_json(output/'cache_audit.json') if args.resume and (output/'cache_audit.json').exists() else []
    # Always recheck full clean inference for transfer heads after a restart.
    audit=[r for r in audit if not (r['model'] in ['resnet18','efficientnet_b0'] and r['condition']=='original')]
    pixel_hashes=read_json(output/'pixel_hashes.json') if args.resume and (output/'pixel_hashes.json').exists() else {}
    fresh_count=sum(o['kind']!='reused' for o in origins.values())
    # Each backbone is evaluated once per batch, shared by its three frozen heads.
    for name in dict.fromkeys(r['model'] for r in records):
        seeds_for_name=[r['seed'] for r in records if r['model']==name]
        completed={(r['model'],r['seed'],r['condition']) for r in audit}
        if all((name,s,c['name']) in completed for s in seeds_for_name for c in CONDITIONS):
            print('Previously completed and audited:',name,flush=True)
            continue
        bundle = make_bundle(name,[r for r in records if r['model']==name],device)
        seeds = list(bundle[2])
        for c in CONDITIONS:
            if all((name,s,c['name']) in completed for s in seeds):continue
            start=time.perf_counter();pixels=pixels_for(images,c)
            h=sha256(pixels.tobytes()).hexdigest()
            if c['name'] in pixel_hashes:assert pixel_hashes[c['name']]==h
            pixel_hashes[c['name']]=h
            keys = {s:f'{name}__seed{s}__{c["name"]}' for s in seeds}
            missing = any(k not in predictions for k in keys.values())
            check = np.arange(len(labels)) if missing or c['group']=='clean' else probe
            fresh = infer_bundle(bundle,pixels[check],device,args.batch_size)
            for seed,key in keys.items():
                existed=key in predictions
                matches=existed and np.array_equal(fresh[seed],predictions[key][check])
                if c['group']=='clean' and existed:assert matches,f'Clean prediction drift: {key}'
                if not existed or not matches:
                    p = fresh[seed] if len(check)==len(labels) else infer_bundle(bundle,pixels,device,args.batch_size)[seed]
                    predictions[key]=p;origins[key]=dict(kind='fresh_missing' if not existed else 'fresh_after_probe_drift')
                    fresh_count+=1
                audit.append(dict(model=name,seed=seed,condition=c['name'],cached=existed,check_rows=len(check),matches=bool(matches),origin=origins[key]['kind']))
            print(f'{name} {c["name"]}: '+', '.join(f'{s}: {np.mean(predictions[k]==labels):.2%}' for s,k in keys.items())+f' ({time.perf_counter()-start:.1f}s)',flush=True)
            save_predictions(output/'paired_predictions.npz',labels=labels,original_train_indices=idx,**predictions)
            save_json(output/'prediction_provenance.json',origins)
            save_json(output/'cache_audit.json',audit)
            save_json(output/'pixel_hashes.json',pixel_hashes)
            save_json(output/'progress.json',dict(status='evaluating',model=name,condition=c['name'],fresh_prediction_arrays=fresh_count))
        del bundle
        if device=='mps':torch.mps.empty_cache()
    rows=[]
    for r in records:
        clean=predictions[f'{r["model"]}__seed{r["seed"]}__original']
        for c in CONDITIONS:
            key=f'{r["model"]}__seed{r["seed"]}__{c["name"]}';p=predictions[key]
            rows.append(dict(model=r['model'],seed=r['seed'],condition=c['name'],group=c['group'],origin=origins[key]['kind'],**metrics(labels,p),
                             correct_to_incorrect=int(np.sum((clean==labels)&(p!=labels))),incorrect_to_correct=int(np.sum((clean!=labels)&(p==labels)))))
    assert len(rows)==17*37 and len(predictions)==17*37
    save_json(output/'metrics.json',rows);save_json(output/'cache_audit.json',audit);save_json(output/'prediction_provenance.json',origins)
    write_csv(output/'condition_metrics.csv',[{k:v for k,v in r.items() if k!='confusion_matrix'} for r in rows])
    for p,h in protected.items():assert digest(p)==h,p
    verification=dict(metric_rows=len(rows),fresh_prediction_arrays=fresh_count,cached_prediction_arrays=len(rows)-fresh_count,
                      cached_probe_drifts=sum(r['cached'] and not r['matches'] for r in audit),full_clean_rows_per_model=9766,
                      same_pixel_hashes_for_every_pipeline=pixel_hashes,checkpoint_hashes_unchanged=len(records),
                      protected_files_unchanged=True,no_retraining=True,no_test_images_loaded=True)
    save_json(output/'verification.json',verification);save_json(output/'progress.json',dict(status='complete'))
    save_json(RESULTS/'research_questions/latest_run.json',dict(run_directory=str(output)))
    print('Completed:',output,flush=True)


if __name__=='__main__':main()
