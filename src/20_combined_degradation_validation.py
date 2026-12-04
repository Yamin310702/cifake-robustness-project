"""Frozen CIFAKE blur -> JPEG evaluation, paired controls and audited report."""
import argparse
from datetime import datetime
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from common import ROOT,RESULTS,SOURCE,DATA,save_json
from combined_degradations import BLURS,QUALITIES,blur_batch,jpeg_batch
from spatial_frequency_cnn import SpatialFrequencyCNN,spectrum_from_uint8,prepare_inputs
from mobilenet_transfer import build_model,extract_batch
from test_statistics import write_csv
import numpy as np
import torch
from datasets import load_dataset

spec=importlib.util.spec_from_file_location('optical_evaluation',ROOT/'src/18_motion_defocus_validation.py')
optical=importlib.util.module_from_spec(spec);spec.loader.exec_module(optical)


def infer(model,name,pixels,device,batch_size):
    raw=torch.from_numpy(pixels)
    spectrum=spectrum_from_uint8(raw) if name!='mobilenet' else None
    chunks=[]
    with torch.inference_mode():
        for start in range(0,len(raw),batch_size):
            x=raw[start:start+batch_size]
            if name=='mobilenet':logits=model.classifier(extract_batch(model,x,device))
            else:
                rgb,freq=prepare_inputs(x,device,spectrum[start:start+batch_size]);logits=model(rgb,freq)
            chunks.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(chunks)


def preview(images,labels,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=images[[np.flatnonzero(labels==i)[0] for i in [0,1]]]
    columns=[('Clean',selected),('JPEG 50',jpeg_batch(selected,50))]
    for name in ['blur_r1.0','motion_l5_a45','defocus_r2']:
        b=next(c for c in BLURS if c['name']==name);blurred=blur_batch(selected,b)
        columns.extend([(name,blurred),(name+' + JPEG50',jpeg_batch(blurred,50))])
    fig,axes=plt.subplots(2,len(columns),figsize=(16,4))
    for col,(name,pixels) in enumerate(columns):
        for row in range(2):
            axes[row,col].imshow(pixels[row].transpose(1,2,0),interpolation='nearest');axes[row,col].set_xticks([]);axes[row,col].set_yticks([]);axes[row,col].set_title(name,fontsize=8)
    axes[0,0].set_ylabel('FAKE');axes[1,0].set_ylabel('REAL')
    fig.suptitle('Fixed examples: native blur first, JPEG second');fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['auto','mps','cpu'],default='auto');parser.add_argument('--batch-size',type=int,default=128);parser.add_argument('--preview-only',action='store_true')
    args=parser.parse_args()
    if args.batch_size<1:parser.error('Batch size must be positive')
    source=json.loads(SOURCE.read_text());cleanup=json.loads((RESULTS/'cleanup_summary.json').read_text())
    assert cleanup['source']==source and not any(cleanup['unique_hash_overlaps_between_splits'].values())
    assert optical.digest(DATA/'split_indices_clean.npz')==cleanup['clean_indices_sha256']
    idx=np.load(DATA/'split_indices_clean.npz')['val_idx']
    data=load_dataset(source['repository'],revision=source['revision'],split='train')
    assert data._fingerprint==source['splits']['train']['fingerprint'] and data.features['label'].names==['FAKE','REAL']
    selected=data.select(idx.tolist());images=np.stack([np.asarray(r['image']).transpose(2,0,1) for r in selected]);labels=np.array(selected['label'])
    assert images.shape==(9766,3,32,32) and np.array_equal(np.bincount(labels),[4766,5000])
    if args.preview_only:
        folder=ROOT/'tmp/combined_degradation';folder.mkdir(parents=True,exist_ok=True);preview(images,labels,folder/'examples.png');print(folder/'examples.png',flush=True);return
    device=('mps' if torch.backends.mps.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True,warn_only=True)
    prior=Path(json.loads((RESULTS/'motion_defocus/latest_run.json').read_text())['run_directory']);pc=json.loads((prior/'config.json').read_text())
    adaptation=Path(pc['adaptation_run']);gaussian=np.load(adaptation/'paired_validation_predictions.npz',allow_pickle=False);old=np.load(prior/'paired_predictions.npz',allow_pickle=False)
    assert pc['source']==source and pc['clean_indices_sha256']==cleanup['clean_indices_sha256']
    for archive in [old,gaussian]:
        assert np.array_equal(archive['labels'],labels) and np.array_equal(archive['original_train_indices'],idx)
    paths=[Path(p) for p in pc['protected_before_sha256']]+[prior/'config.json',prior/'paired_predictions.npz',RESULTS/'motion_defocus/latest_run.json']
    paths+=list((ROOT/'docs').glob('*.md'))+list((RESULTS/'summary').glob('*'))+list((RESULTS/'figures').glob('*'))
    protected={str(p):optical.digest(p) for p in paths if p.is_file()}
    output=RESULTS/'combined_degradation'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f');output.mkdir(parents=True,exist_ok=False)
    config=dict(device=device,batch_size=args.batch_size,source=source,clean_indices_sha256=cleanup['clean_indices_sha256'],prior_motion_run=str(prior),adaptation_run=str(adaptation),checkpoints=pc['checkpoints'],blurs=BLURS,jpeg_qualities=QUALITIES,order='native blur -> JPEG encode/decode 4:2:0 -> model preprocessing; spectrum from final decoded pixels',primary_seed=42,no_retraining=True,no_test_evaluation=True,protected_before_sha256=protected,scope='Exploratory synthetic sharing-chain validation; previously used development images; not independent real-camera evaluation')
    save_json(output/'config.json',config)
    config['versions']={n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','scipy','Pillow','datasets','scikit-learn']}
    save_json(output/'config.json',config)
    for name in ['20_combined_degradation_validation.py','combined_degradations.py','optical_blurs.py','18_motion_defocus_validation.py','spatial_frequency_cnn.py','mobilenet_transfer.py','common.py','test_statistics.py','extension_statistics.py']:
        shutil.copyfile(ROOT/'src'/name,output/name)
    shutil.copyfile(ROOT/'docs/COMBINED_DEGRADATION_PLAN.md',output/'COMBINED_DEGRADATION_PLAN.md');preview(images,labels,output/'examples.png')
    print('Combined degradation run:',output,flush=True)
    models={}
    for c in config['checkpoints']:
        assert optical.digest(c['path'])==c['sha256']
        model=build_model(pretrained=False) if c['model']=='mobilenet' else SpatialFrequencyCNN('rgb_frequency')
        model.load_state_dict(torch.load(c['path'],map_location='cpu',weights_only=True)['model_state_dict'],strict=True)
        models[c['model'],c['seed']]=model.to(device).eval()
    predictions,rows,control_audit={},[],[]
    probe=np.concatenate([np.flatnonzero(labels==i)[:16] for i in [0,1]])
    controls=[dict(name='original',family='original',quality=0)]+[dict(name=f'jpeg_q{q}',family='jpeg',quality=q) for q in QUALITIES]+[dict(**b,quality=0) for b in BLURS]
    for c in controls:
        pixels=images if c['family']=='original' else (jpeg_batch(images,c['quality']) if c['family']=='jpeg' else blur_batch(images,c))
        reference=old if c['family'] in ['motion','defocus'] else gaussian
        for (name,seed),model in models.items():
            key=f'{name}__seed{seed}__{c["name"]}';expected=reference[key]
            check_idx=np.arange(len(labels)) if c['family']=='original' else probe
            fresh=infer(model,name,pixels[check_idx],device,args.batch_size)
            matches=np.array_equal(fresh,expected[check_idx])
            if c['family']=='original':assert matches,f'Clean inference drift: {key}'
            p=expected.copy() if matches else infer(model,name,pixels,device,args.batch_size)
            origin='cached_verified' if matches else 'fresh_control_after_probe_drift'
            predictions[key]=p;result=optical.statistics(labels,p)
            rows.append(dict(model=name,seed=seed,condition=c['name'],family=c['family'],blur_name=c['name'] if c['quality']==0 else '',quality=c['quality'],origin=origin,**result))
            control_audit.append(dict(model=name,seed=seed,condition=c['name'],probe_rows=len(check_idx),probe_matches=bool(matches),origin=origin))
        print('Verified control:',c['name'],flush=True)
    for b in BLURS:
        blurred=blur_batch(images,b)
        for q in QUALITIES:
            condition=f'{b["name"]}__jpeg_q{q}';pixels=jpeg_batch(blurred,q)
            for (name,seed),model in models.items():
                p=infer(model,name,pixels,device,args.batch_size);key=f'{name}__seed{seed}__{condition}';predictions[key]=p
                result=optical.statistics(labels,p)
                rows.append(dict(model=name,seed=seed,condition=condition,family=b['family'],blur_name=b['name'],quality=q,origin='fresh_compound',**result))
                print(f'{key}: accuracy={result["accuracy"]:.2%}, F1={result["macro_f1"]:.4f}',flush=True)
            save_json(output/'progress.json',dict(status='evaluating',condition=condition));save_json(output/'metrics.json',rows)
            np.savez_compressed(output/'paired_predictions.npz',labels=labels,original_train_indices=idx,**predictions)
    # Independent count-based audit, including controls and paired error changes.
    for r in rows:
        p=predictions[f'{r["model"]}__seed{r["seed"]}__{r["condition"]}']
        tn=int(np.sum((labels==0)&(p==0)));fp=int(np.sum((labels==0)&(p==1)));fn=int(np.sum((labels==1)&(p==0)));tp=int(np.sum((labels==1)&(p==1)))
        expected=[(tn+tp)/len(labels),.5*(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn)),tn/(tn+fp),tp/(tp+fn)]
        np.testing.assert_allclose(expected,[r[k] for k in ['accuracy','macro_f1','fake_recall','real_recall']],rtol=0,atol=1e-12)
        assert r['confusion_matrix']==[[tn,fp],[fn,tp]]
        clean=predictions[f'{r["model"]}__seed{r["seed"]}__original'];r['clean_correct_to_incorrect']=int(np.sum((clean==labels)&(p!=labels)));r['clean_incorrect_to_correct']=int(np.sum((clean!=labels)&(p==labels)))
        if r['origin']=='fresh_compound':
            blur=predictions[f'{r["model"]}__seed{r["seed"]}__{r["blur_name"]}'];jpeg=predictions[f'{r["model"]}__seed{r["seed"]}__jpeg_q{r["quality"]}']
            bm,jm=optical.statistics(labels,blur),optical.statistics(labels,jpeg)
            for field in ['accuracy','macro_f1']:
                r[field+'_difference_from_blur']=r[field]-bm[field];r[field+'_difference_from_jpeg']=r[field]-jm[field]
            r['blur_correct_to_compound_incorrect']=int(np.sum((blur==labels)&(p!=labels)));r['blur_incorrect_to_compound_correct']=int(np.sum((blur!=labels)&(p==labels)))
    save_json(output/'metrics.json',rows);save_json(output/'control_verification.json',control_audit)
    fields=list(dict.fromkeys(k for r in rows for k in r if k!='confusion_matrix'))
    write_csv(output/'condition_metrics.csv',[{k:r.get(k,'') for k in fields} for r in rows])
    summary=[]
    for name,seed in models:
        for family in ['gaussian','motion','defocus']:
            for q in QUALITIES:
                subset=[r for r in rows if r['model']==name and r['seed']==seed and r['family']==family and r['quality']==q]
                assert len(subset)==3
                summary.append(dict(model=name,seed=seed,family=family,quality=q,mean_accuracy=float(np.mean([r['accuracy'] for r in subset])),mean_macro_f1=float(np.mean([r['macro_f1'] for r in subset])),accuracy_difference_from_blur=float(np.mean([r['accuracy_difference_from_blur'] for r in subset])),accuracy_difference_from_jpeg=float(np.mean([r['accuracy_difference_from_jpeg'] for r in subset]))))
    write_csv(output/'family_summary.csv',summary)
    contrasts=[];delta=[]
    for family in ['gaussian','motion','defocus']:
        blur_names=[b['name'] for b in BLURS if b['family']==family]
        for q in QUALITIES:
            correct=lambda name,condition:(predictions[f'{name}__seed42__{condition}']==labels).astype(float)
            c=np.mean([correct('blur_consistency',f'{b}__jpeg_q{q}') for b in blur_names],axis=0)
            blur=np.mean([correct('blur_consistency',b) for b in blur_names],axis=0)
            original=np.mean([correct('source_original',f'{b}__jpeg_q{q}') for b in blur_names],axis=0)
            for comparison,values in [('compound_minus_blur',c-blur),('consistency_minus_original_compound',c-original)]:
                contrasts.append(dict(family=family,quality=q,comparison=comparison));delta.append(values)
    delta=np.stack(delta,axis=1);rng=np.random.default_rng(42);draws=np.empty((10000,len(contrasts)))
    for start in range(0,10000,50):draws[start:start+50]=delta[rng.integers(0,len(labels),size=(50,len(labels)))].mean(axis=1)
    intervals=[]
    for j,c in enumerate(contrasts):
        ci=np.quantile(draws[:,j],[.025,.975,.05/24,1-.05/24]);intervals.append(dict(**c,difference=float(delta[:,j].mean()),ci95_low=float(ci[0]),ci95_high=float(ci[1]),bonferroni_twelve_low=float(ci[2]),bonferroni_twelve_high=float(ci[3])))
    write_csv(output/'paired_accuracy_intervals.csv',intervals);np.savez_compressed(output/'bootstrap_samples.npz',draws=draws)
    for p,h in protected.items():assert optical.digest(p)==h,p
    verification=dict(metric_rows_independently_verified=len(rows),checkpoint_hashes_unchanged=len(models),full_clean_predictions_reproduced=True,balanced_control_probe_rows=32,control_probe_drifts=sum(not r['probe_matches'] for r in control_audit),protected_originals_unchanged=True,no_retraining=True,no_test_evaluation=True)
    save_json(output/'verification.json',verification);save_json(output/'progress.json',dict(status='complete'))
    save_json(RESULTS/'combined_degradation/latest_run.json',dict(run_directory=str(output)))
    print('Completed:',output,flush=True)


if __name__=='__main__':main()
