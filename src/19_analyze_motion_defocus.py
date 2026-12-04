"""Independent saved-prediction audit and report for motion/defocus evaluation."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from common import ROOT, RESULTS, save_json
from test_statistics import write_csv
import numpy as np


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args(); run=args.run.resolve()
    config=json.loads((run/'config.json').read_text())
    assert json.loads((run/'progress.json').read_text())['status']=='complete'
    owned={RESULTS/'summary/artifact_manifest.json',ROOT/'docs/MOTION_DEFOCUS_RESULTS.md'}
    owned.update((RESULTS/'summary').glob('motion_defocus_*'));owned.update((RESULTS/'figures').glob('motion_defocus_*'))
    for path,h in config['protected_before_sha256'].items():
        if Path(path) not in owned:
            assert digest(path)==h,path
    saved=np.load(run/'paired_predictions.npz',allow_pickle=False)
    y=saved['labels']; idx=saved['original_train_indices']
    assert np.array_equal(idx,np.load(ROOT/'data/split_indices_clean.npz')['val_idx'])
    assert len(y)==9766 and np.array_equal(np.bincount(y),[4766,5000])
    rows=json.loads((run/'metrics.json').read_text())
    for r in rows:
        p=saved[f'{r["model"]}__seed{r["seed"]}__{r["name"]}']
        assert len(p)==len(y) and np.isin(p,[0,1]).all()
        tn=int(np.sum((y==0)&(p==0))); fp=int(np.sum((y==0)&(p==1)))
        fn=int(np.sum((y==1)&(p==0))); tp=int(np.sum((y==1)&(p==1)))
        f1=.5*(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn))
        np.testing.assert_allclose([(tn+tp)/len(y),f1,tn/(tn+fp),tp/(tp+fn),np.mean(p==1)],
                                   [r[k] for k in ['accuracy','macro_f1','fake_recall','real_recall','predicted_real_fraction']],rtol=0,atol=1e-12)
        assert r['confusion_matrix']==[[tn,fp],[fn,tp]]
        clean=saved[f'{r["model"]}__seed{r["seed"]}__original']
        assert r['correct_to_incorrect']==int(np.sum((clean==y)&(p!=y)))
        assert r['incorrect_to_correct']==int(np.sum((clean!=y)&(p==y)))
    summaries=list(csv.DictReader((run/'family_summary.csv').open()))
    for r in summaries:
        subset=[v for v in rows if v['model']==r['model'] and v['seed']==int(r['seed']) and v['family']==r['family']]
        assert len(subset)==(9 if r['family']=='motion' else 3)
        np.testing.assert_allclose([float(r[k]) for k in ['mean_accuracy','mean_macro_f1','worst_fake_recall']],
                                   [np.mean([v['accuracy'] for v in subset]),np.mean([v['macro_f1'] for v in subset]),min(v['fake_recall'] for v in subset)],rtol=0,atol=1e-12)
    primary={(r['model'],r['family']):r for r in summaries if int(r['seed'])==42}
    samples=np.load(run/'bootstrap_samples.npz')
    intervals=list(csv.DictReader((run/'paired_intervals.csv').open()))
    for r in intervals:
        values=samples[f'{r["family"]}__{r["model"]}__minus__{r["reference"]}']
        assert values.shape==(10000,)
        point=float(primary[r['model'],r['family']]['mean_macro_f1'])-float(primary[r['reference'],r['family']]['mean_macro_f1'])
        np.testing.assert_allclose(point,float(r['difference']),rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.quantile(values,[.025,.975,.05/12,1-.05/12]),[float(r[k]) for k in ['ci95_low','ci95_high','bonferroni_six_low','bonferroni_six_high']],rtol=0,atol=1e-12)
    for c in config['checkpoints']:
        assert digest(c['path'])==c['sha256']
    variability=[]
    for family in ['motion','defocus']:
        for name in ['source_original','blur_ce','blur_consistency']:
            subset=[r for r in summaries if r['model']==name and r['family']==family]
            values=[float(r['mean_accuracy']) for r in subset]; f1=[float(r['mean_macro_f1']) for r in subset]
            variability.append(dict(model=name,family=family,seeds=len(subset),accuracy_mean=float(np.mean(values)),accuracy_sample_sd=float(np.std(values,ddof=1)),macro_f1_mean=float(np.mean(f1)),macro_f1_sample_sd=float(np.std(f1,ddof=1))))
    write_csv(run/'seed_variability.csv',variability)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['source_original','blur_ce','blur_consistency','mobilenet']
    captions=['Original CNN','Gaussian CE','Gaussian consistency','MobileNet']
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for col,family in enumerate(['motion','defocus']):
        levels=[3,5,7] if family=='motion' else [1,2,3]
        for name,caption in zip(names,captions):
            clean=next(r for r in rows if r['model']==name and r['seed']==42 and r['family']=='original')
            for row,field in enumerate(['accuracy','macro_f1']):
                values=[clean[field]]+[np.mean([r[field] for r in rows if r['model']==name and r['seed']==42 and r['family']==family and r['strength']==s]) for s in levels]
                axes[row,col].plot(range(4),np.array(values)*100,marker='o',label=caption)
                axes[row,col].set_xticks(range(4),['Clean']+[str(s) for s in levels])
                axes[row,col].set(xlabel='Motion support (pixels), averaged over 3 angles' if family=='motion' else 'Defocus disk radius (pixels)',ylabel='Accuracy (%)' if row==0 else 'Macro F1 (%)',ylim=(0,103))
                axes[row,col].grid(alpha=.2)
        axes[0,col].legend(fontsize=8)
    fig.suptitle('Frozen models: synthetic motion/defocus transfer - primary seed 42')
    fig.tight_layout();fig.savefig(run/'comparison.png',dpi=170);plt.close(fig)
    report=['# Motion and defocus blur: frozen-checkpoint transfer evaluation','','## မြန်မာလို ရှင်းလင်းချက်','',
            'Model တွေကို ပြန်မလေ့ကျင့်ဘဲ တူညီတဲ့ CIFAKE validation ပုံ ၉,၇၆၆ ပုံကို motion blur နဲ့ defocus blur ပြောင်းပြီး စစ်ထားပါတယ်။ Gaussian blur နဲ့ လေ့ကျင့်ထားတဲ့ model က မသင်ပေးရသေးတဲ့ blur အမျိုးအစားတွေကိုပါ ခံနိုင်သလားဆိုတာ စမ်းသပ်ခြင်းပါ။ Test ပုံတွေကို ထပ်မသုံးထားပါဘူး။','',
            'Motion blur မှာ lengths 3/5/7 နဲ့ angles 0/45/90 စုစုပေါင်း ၉ မျိုး၊ defocus blur မှာ disk radius 1/2/3 စုစုပေါင်း ၃ မျိုးပါပါတယ်။ Family တစ်ခုချင်းစီအတွင်း conditions ကို တူညီတဲ့အလေးချိန်နဲ့ ပျမ်းမျှတွက်ထားပါတယ်။ Family နှစ်ခုရဲ့ severity တူတယ်လို့ မယူဆထားပါဘူး။','',
            '## Primary seed 42 results','','| Model | Motion mean accuracy | Motion mean macro-F1 | Defocus mean accuracy | Defocus mean macro-F1 |','| --- | ---: | ---: | ---: | ---: |']
    for name,caption in zip(names,captions):
        m,d=primary[name,'motion'],primary[name,'defocus']
        report.append(f'| {caption} | {float(m["mean_accuracy"]):.2%} | {float(m["mean_macro_f1"]):.4f} | {float(d["mean_accuracy"]):.2%} | {float(d["mean_macro_f1"]):.4f} |')
    for family in ['motion','defocus']:
        before=float(primary['source_original',family]['mean_accuracy']);after=float(primary['blur_consistency',family]['mean_accuracy'])
        report+=['',f'{family}: မူလ model ရဲ့ ပျမ်းမျှ accuracy {before:.2%} မှ Gaussian-consistency model ရဲ့ {after:.2%} သို့ ပြောင်းပြီး {100*(after-before):+.2f} percentage points ကွာခြားပါတယ်။']
        contrast=next(r for r in intervals if r['family']==family and r['model']=='blur_consistency' and r['reference']=='blur_ce')
        low,high=float(contrast['bonferroni_six_low']),float(contrast['bonferroni_six_high'])
        if low <= 0 <= high:
            report+=['',f'{family}: Consistency နဲ့ Gaussian CE တစ်ခုတည်းကို နှိုင်းယှဉ်တဲ့ adjusted interval ထဲမှာ သုညပါဝင်ပါတယ်။ ဒါကြောင့် consistency ထပ်ထည့်ခြင်းက ဒီ family မှာ ရှင်းလင်းစွာ ပိုကောင်းတယ်လို့ မဆိုနိုင်သေးပါဘူး။']
        elif low>0:
            report+=['',f'{family}: Consistency minus CE ရဲ့ adjusted interval က သုညအထက်မှာ ရှိပါတယ်။ ဒီ fixed-model validation နှိုင်းယှဉ်မှုမှာ consistency ရဲ့ ထပ်တိုးအကျိုးကို တွေ့ရပါတယ်။ Training/selection uncertainty မပါဝင်တဲ့ exploratory အထောက်အထားဖြစ်ပါတယ်။']
    old=list(csv.DictReader((Path(config['adaptation_run'])/'model_summary.csv').open()))
    report+=['','## Prior Gaussian results: historical reference','','These are saved results from the earlier Gaussian adaptation run, not newly inferred Gaussian conditions.','','| Model | Mean Gaussian blur accuracy | Mean Gaussian blur macro-F1 |','| --- | ---: | ---: |']
    for name,caption in zip(names,captions):
        r=next(v for v in old if v['model']==name and int(v['seed'])==42)
        report.append(f'| {caption} | {float(r["mean_blur_accuracy"]):.2%} | {float(r["mean_blur_macro_f1"]):.4f} |')
    report+=['','## Paired exploratory intervals','','Differences are raw macro-F1 units for the family average, seed 42; 10,000 paired image-row resamples. Quantile intervals condition on fixed selected models and exclude training/selection uncertainty. Bonferroni bounds cover the six planned contrasts.','','| Family | Comparison | Difference | 95% interval | Bonferroni interval |','| --- | --- | ---: | --- | --- |']
    for r in intervals:
        report.append(f'| {r["family"]} | {r["model"]} minus {r["reference"]} | {float(r["difference"]):+.5f} | [{float(r["ci95_low"]):+.5f}, {float(r["ci95_high"]):+.5f}] | [{float(r["bonferroni_six_low"]):+.5f}, {float(r["bonferroni_six_high"]):+.5f}] |')
    report+=['','## Across-seed variation','','Sample SD across the three previously trained seeds; no new training is performed. MobileNet remains a single-seed reference.','','| Model | Family | Mean accuracy | SD (percentage points) | Mean macro-F1 | SD |','| --- | --- | ---: | ---: | ---: | ---: |']
    for r in variability:
        report.append(f'| {r["model"]} | {r["family"]} | {r["accuracy_mean"]:.2%} | {100*r["accuracy_sample_sd"]:.3f} | {r["macro_f1_mean"]:.4f} | {r["macro_f1_sample_sd"]:.4f} |')
    report+=['','## Interpretation limits','','These synthetic blur families were absent from the custom Gaussian-adaptation training. However, the same validation images were already used for development/selection, and the original test was examined in the earlier study. This is exploratory transfer evidence, not a fresh held-out or real-camera evaluation. Kernel lengths and radii are not severity-matched. Uniform straight-line motion and uniform disk defocus omit spatially varying depth, camera trajectories and lens aberrations. No mixed-blur fine-tuning, threshold selection or test evaluation was performed.','',
             'Every original clean prediction was reproduced through full image preprocessing and checkpoint inference. All checkpoint hashes and protected study artifacts were verified unchanged. Per-condition tables retain all angles, both class recalls, predicted REAL fraction, and clean-to-corruption error transitions.','',
             f'Full run: `{run.relative_to(ROOT)}`. [Fixed protocol](MOTION_DEFOCUS_PLAN.md).','','![Transfer comparison](../results/figures/motion_defocus_comparison.png)','','![Fixed examples](../results/figures/motion_defocus_examples.png)']
    report_path=ROOT/'docs/MOTION_DEFOCUS_RESULTS.md';report_path.write_text('\n'.join(report)+'\n')
    verification=dict(independent_count_based_metric_rows_verified=len(rows),clean_validation_rows=9766,checkpoint_hashes_verified=len(config['checkpoints']),all_family_summaries_and_interval_quantiles_verified=True,original_artifacts_unchanged=True,no_retraining=True,no_test_evaluation=True)
    save_json(run/'independent_verification.json',verification)
    shutil.copyfile(ROOT/'src/19_analyze_motion_defocus.py',run/'19_analyze_motion_defocus.py')
    log=RESULTS/'logs/18_motion_defocus_validation.log'
    if log.exists() and str(run) in log.read_text():shutil.copyfile(log,run/'evaluation.log')
    for src,dst in [('condition_metrics.csv','conditions.csv'),('family_summary.csv','family_summary.csv'),('seed_variability.csv','seed_variability.csv'),('paired_intervals.csv','intervals.csv'),('independent_verification.json','verification.json')]:
        shutil.copyfile(run/src,RESULTS/'summary'/f'motion_defocus_{dst}')
    for name in ['comparison','examples']:shutil.copyfile(run/f'{name}.png',RESULTS/'figures'/f'motion_defocus_{name}.png')
    manifest_path=RESULTS/'summary/artifact_manifest.json';manifest=json.loads(manifest_path.read_text())
    additions=[ROOT/'src/optical_blurs.py',ROOT/'src/18_motion_defocus_validation.py',ROOT/'src/19_analyze_motion_defocus.py',ROOT/'tests/test_optical_blurs.py',ROOT/'docs/MOTION_DEFOCUS_PLAN.md',report_path]
    additions+=list((RESULTS/'summary').glob('motion_defocus_*'))+list((RESULTS/'figures').glob('motion_defocus_*'))
    for p in additions:manifest['files'][str(p.relative_to(ROOT))]=digest(p)
    for p in manifest['files']:manifest['files'][p]=digest(ROOT/p)
    manifest['files']=dict(sorted(manifest['files'].items()));manifest['last_updated']=datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat()
    manifest['motion_defocus']=dict(run=str(run.relative_to(ROOT)),inference_only=True,new_test_evaluation=False)
    save_json(manifest_path,manifest)
    print(f'Verified {len(rows)} conditions and {len(config["checkpoints"])} checkpoints; exported {report_path}',flush=True)
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':main()
