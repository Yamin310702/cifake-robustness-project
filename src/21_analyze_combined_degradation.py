"""Audit saved compound predictions and export paired-control comparison."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from hashlib import sha256
from common import ROOT,RESULTS,save_json
from test_statistics import write_csv
import numpy as np


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args();run=args.run.resolve()
    config=json.loads((run/'config.json').read_text());assert json.loads((run/'progress.json').read_text())['status']=='complete'
    owned={RESULTS/'summary/artifact_manifest.json',ROOT/'docs/COMBINED_DEGRADATION_RESULTS.md'}
    owned.update((RESULTS/'summary').glob('combined_degradation_*'));owned.update((RESULTS/'figures').glob('combined_degradation_*'))
    for p,h in config['protected_before_sha256'].items():
        if Path(p) not in owned:assert digest(p)==h,p
    saved=np.load(run/'paired_predictions.npz',allow_pickle=False);y=saved['labels']
    assert len(y)==9766 and np.array_equal(np.bincount(y),[4766,5000])
    assert np.array_equal(saved['original_train_indices'],np.load(ROOT/'data/split_indices_clean.npz')['val_idx'])
    rows=json.loads((run/'metrics.json').read_text())
    lookup={(r['model'],r['seed'],r['condition']):r for r in rows}
    for r in rows:
        p=saved[f'{r["model"]}__seed{r["seed"]}__{r["condition"]}'];assert len(p)==len(y) and np.isin(p,[0,1]).all()
        tn=int(np.sum((y==0)&(p==0)));fp=int(np.sum((y==0)&(p==1)));fn=int(np.sum((y==1)&(p==0)));tp=int(np.sum((y==1)&(p==1)))
        np.testing.assert_allclose([(tn+tp)/len(y),.5*(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn)),tn/(tn+fp),tp/(tp+fn),np.mean(p==1)],[r[k] for k in ['accuracy','macro_f1','fake_recall','real_recall','predicted_real_fraction']],rtol=0,atol=1e-12)
        assert r['confusion_matrix']==[[tn,fp],[fn,tp]]
        clean=saved[f'{r["model"]}__seed{r["seed"]}__original']
        assert r['clean_correct_to_incorrect']==int(np.sum((clean==y)&(p!=y)))
        assert r['clean_incorrect_to_correct']==int(np.sum((clean!=y)&(p==y)))
        if r['origin']=='fresh_compound':
            blur=saved[f'{r["model"]}__seed{r["seed"]}__{r["blur_name"]}']
            assert r['blur_correct_to_compound_incorrect']==int(np.sum((blur==y)&(p!=y)))
            assert r['blur_incorrect_to_compound_correct']==int(np.sum((blur!=y)&(p==y)))
            for reference,condition in [('blur',r['blur_name']),('jpeg',f'jpeg_q{r["quality"]}')]:
                control=lookup[r['model'],r['seed'],condition]
                for field in ['accuracy','macro_f1']:np.testing.assert_allclose(r[field]-control[field],r[field+'_difference_from_'+reference],rtol=0,atol=1e-12)
    summary=list(csv.DictReader((run/'family_summary.csv').open()))
    for r in summary:
        subset=[v for v in rows if v['model']==r['model'] and v['seed']==int(r['seed']) and v['family']==r['family'] and v['quality']==int(r['quality'])]
        assert len(subset)==3
        for field,key in [('accuracy','mean_accuracy'),('macro_f1','mean_macro_f1'),('accuracy_difference_from_blur','accuracy_difference_from_blur'),('accuracy_difference_from_jpeg','accuracy_difference_from_jpeg')]:
            np.testing.assert_allclose(np.mean([v[field] for v in subset]),float(r[key]),rtol=0,atol=1e-12)
    primary={(r['model'],r['family'],int(r['quality'])):r for r in summary if int(r['seed'])==42}
    intervals=list(csv.DictReader((run/'paired_accuracy_intervals.csv').open()));samples=np.load(run/'bootstrap_samples.npz')['draws'];assert samples.shape==(10000,12)
    for i,r in enumerate(intervals):
        model=primary['blur_consistency',r['family'],int(r['quality'])]
        point=float(model['accuracy_difference_from_blur']) if r['comparison']=='compound_minus_blur' else float(model['mean_accuracy'])-float(primary['source_original',r['family'],int(r['quality'])]['mean_accuracy'])
        np.testing.assert_allclose(point,float(r['difference']),rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.quantile(samples[:,i],[.025,.975,.05/24,1-.05/24]),[float(r[k]) for k in ['ci95_low','ci95_high','bonferroni_twelve_low','bonferroni_twelve_high']],rtol=0,atol=1e-12)
    for c in config['checkpoints']:assert digest(c['path'])==c['sha256']
    variability=[]
    for family in ['gaussian','motion','defocus']:
        for q in config['jpeg_qualities']:
            for name in ['source_original','blur_ce','blur_consistency']:
                selected=[r for r in summary if r['model']==name and r['family']==family and int(r['quality'])==q]
                a=[float(r['mean_accuracy']) for r in selected];f=[float(r['mean_macro_f1']) for r in selected]
                variability.append(dict(model=name,family=family,quality=q,seeds=len(a),accuracy_mean=float(np.mean(a)),accuracy_sample_sd=float(np.std(a,ddof=1)),macro_f1_mean=float(np.mean(f)),macro_f1_sample_sd=float(np.std(f,ddof=1))))
    write_csv(run/'seed_variability.csv',variability)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['source_original','blur_ce','blur_consistency','mobilenet'];captions=['Original CNN','Gaussian CE','Gaussian consistency','MobileNet']
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for col,family in enumerate(['gaussian','motion','defocus']):
        for name,caption in zip(names,captions):
            controls=[r for r in rows if r['model']==name and r['seed']==42 and r['family']==family and r['quality']==0]
            for row,field in enumerate(['accuracy','macro_f1']):
                values=[np.mean([r[field] for r in controls])]+[float(primary[name,family,q]['mean_'+field]) for q in config['jpeg_qualities']]
                axes[row,col].plot(range(3),100*np.array(values),marker='o',label=caption)
                axes[row,col].set_xticks(range(3),['Blur only','+ JPEG70','+ JPEG50'])
                axes[row,col].set(ylabel='Accuracy (%)' if row==0 else 'Macro F1 (%)',ylim=(0,103),title=family if row==0 else '')
                axes[row,col].grid(alpha=.2)
        axes[0,col].legend(fontsize=8)
    fig.suptitle('Frozen models - blur first, JPEG second - primary seed 42; equal setting weights')
    fig.tight_layout();fig.savefig(run/'comparison.png',dpi=170);plt.close(fig)
    report=['# Blur followed by JPEG: controlled compound degradation','','## မြန်မာလို ရှင်းလင်းချက်','',
            'CIFAKE validation ပုံ ၉,၇၆၆ ပုံကို blur အရင်လုပ်ပြီး JPEG quality 70/50 နဲ့ ထပ်ချုံ့ထားပါတယ်။ Model တွေကို ပြန်မလေ့ကျင့်ထားသလို test set ကိုလည်း ထပ်မသုံးထားပါဘူး။ Gaussian training က blur + JPEG ပေါင်းစပ်မှုအတွက်ပါ အသုံးဝင်သလားဆိုတာ စစ်ခြင်းပါ။','',
            'Family တစ်ခုချင်းစီမှာ Gaussian radii 0.5/1.0/1.5၊ motion support 5 ရဲ့ angles 0/45/90၊ defocus radii 1/2/3 သုံးခုစီ ပါပါတယ်။ Family/quality တစ်ခုအတွက် setting သုံးခုကို တူညီတဲ့အလေးချိန်နဲ့ ပျမ်းမျှတွက်ထားပါတယ်။','',
            '## Primary seed 42: accuracy','','| Blur family | JPEG quality | Original CNN compound | Gaussian CE compound | Gaussian consistency compound | MobileNet compound | Consistency change vs blur only (pp) |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for family in ['gaussian','motion','defocus']:
        for q in config['jpeg_qualities']:
            values=[float(primary[n,family,q]['mean_accuracy']) for n in names];delta=100*float(primary['blur_consistency',family,q]['accuracy_difference_from_blur'])
            report.append(f'| {family} | {q} | {values[0]:.2%} | {values[1]:.2%} | {values[2]:.2%} | {values[3]:.2%} | {delta:+.2f} |')
    changes=[100*float(primary['blur_consistency',f,q]['accuracy_difference_from_blur']) for f in ['gaussian','motion','defocus'] for q in config['jpeg_qualities']]
    report+=['','### အဓိက တွေ့ရှိချက်','',
             f'Consistency model ရဲ့ matched blur-only controls နဲ့ နှိုင်းယှဉ်ရာမှာ JPEG ထပ်ချုံ့ပြီးနောက် ပျမ်းမျှ accuracy က {min(changes):+.2f} မှ {max(changes):+.2f} percentage points အထိ ပြောင်းပါတယ်။ မူလ clean-only CNN ထက် ပိုကောင်းနေခြင်းနဲ့ compression ထပ်ထည့်လို့ ထပ်ကျသွားခြင်းကို သီးခြားကြည့်ရပါမယ်။', '',
             'Motion + JPEG မှာ CE-only နဲ့ consistency ရလဒ်တွေ နီးစပ်နေပါတယ်။ Consistency က condition အားလုံးမှာ အကောင်းဆုံးဖြစ်မယ်လို့ မယူဆသင့်ပါဘူး။ JPEG quality နဲ့ accuracy တို့ အမြဲတမ်း တစ်သမတ်တည်း တက်/ကျမယ်လို့လည်း မယူဆထားပါဘူး။ ဒီ experiment က synthetic chain ကို စစ်ထားတာဖြစ်ပြီး တကယ့် camera/social-platform ပုံစုအပေါ် စစ်ထားတာ မဟုတ်ပါဘူး။']
    report+=['','နောက်ဆုံး column မှာ minus ဖြစ်ရင် JPEG ထပ်ချုံ့ပြီး accuracy ကျသွားတာပါ။ Plus ဖြစ်ရင် accuracy ပြန်တက်လာတာပါ။ Condition တစ်ခုချင်းစီမှာ မှန်ရာကမှားသွားတဲ့ ပုံတွေနဲ့ မှားရာကမှန်လာတဲ့ ပုံတွေကို သီးခြားရေတွက်ထားပါတယ်။ ဒါကြောင့် combined degradation က အမြဲတမ်းပိုဆိုးမယ်လို့ မယူဆထားပါဘူး။','',
             '## Clean and JPEG-only controls','','| Model | Clean | JPEG70 only | JPEG50 only |','| --- | ---: | ---: | ---: |']
    for name,caption in zip(names,captions):
        a=[lookup[name,42,c]['accuracy'] for c in ['original','jpeg_q70','jpeg_q50']]
        report.append(f'| {caption} | {a[0]:.2%} | {a[1]:.2%} | {a[2]:.2%} |')
    report+=['','## Paired accuracy intervals: primary consistency model','','Differences below are percentage points. Bootstrap: 10,000 paired common image-row draws over all three settings/family; intervals condition on fixed checkpoints, exclude training/selection uncertainty, and remain exploratory. Bonferroni bounds account for the 12 planned contrasts.','','| Family | JPEG | Comparison | Difference (pp) | 95% interval (pp) | Adjusted interval (pp) |','| --- | ---: | --- | ---: | --- | --- |']
    for r in intervals:
        report.append(f'| {r["family"]} | {r["quality"]} | {r["comparison"]} | {100*float(r["difference"]):+.2f} | [{100*float(r["ci95_low"]):+.2f}, {100*float(r["ci95_high"]):+.2f}] | [{100*float(r["bonferroni_twelve_low"]):+.2f}, {100*float(r["bonferroni_twelve_high"]):+.2f}] |')
    report+=['','## Across-seed accuracy','','Sample SD across seeds 42/43/44; MobileNet is a single-seed reference. No seed was selected after observing these outcomes.','','| Model | Family | JPEG | Mean accuracy | SD (pp) |','| --- | --- | ---: | ---: | ---: |']
    for r in variability:report.append(f'| {r["model"]} | {r["family"]} | {r["quality"]} | {r["accuracy_mean"]:.2%} | {100*r["accuracy_sample_sd"]:.3f} |')
    audit=json.loads((run/'control_verification.json').read_text());drift=sum(not r['probe_matches'] for r in audit)
    report+=['','## Controls, integrity and interpretation','','All ten checkpoints reproduced their complete clean validation predictions. Cached non-clean controls were checked by fresh inference on a fixed 32-image, label-balanced subset per model/condition; any mismatch triggered full control recomputation. Controls are explicitly marked by origin in the metrics CSV. '+f'Probe mismatches: {drift}.', '',
             'These are synthetic blur-then-JPEG chains, not a collected real-camera or social-platform dataset. The chosen motion angles share support 5 and should not be compared directly with previous averages over lengths 3/5/7. Validation images were already used for development/selection, and the original study test was previously examined. Results do not establish new independent held-out, universal, or real-world performance. No retraining, threshold change, resizing, or reverse-order JPEG-then-blur evaluation was performed.', '',
             f'All {len(rows)} model/condition metric rows were independently count-audited. All source checkpoints and protected earlier study artifacts remained unchanged.', '',
             f'Run: `{run.relative_to(ROOT)}`. [Fixed plan](COMBINED_DEGRADATION_PLAN.md).','','![Compound comparison](../results/figures/combined_degradation_comparison.png)','','![Fixed examples](../results/figures/combined_degradation_examples.png)']
    report_path=ROOT/'docs/COMBINED_DEGRADATION_RESULTS.md';report_path.write_text('\n'.join(report)+'\n')
    save_json(run/'independent_verification.json',dict(metric_rows_verified=len(rows),checkpoint_hashes_verified=len(config['checkpoints']),control_probe_mismatches=drift,all_summaries_and_interval_quantiles_verified=True,original_artifacts_unchanged=True,no_retraining=True,no_test_evaluation=True))
    shutil.copyfile(ROOT/'src/21_analyze_combined_degradation.py',run/'21_analyze_combined_degradation.py')
    log=RESULTS/'logs/20_combined_degradation_validation.log'
    if log.exists() and str(run) in log.read_text():shutil.copyfile(log,run/'evaluation.log')
    for a,b in [('condition_metrics.csv','conditions.csv'),('family_summary.csv','family_summary.csv'),('seed_variability.csv','seed_variability.csv'),('paired_accuracy_intervals.csv','intervals.csv'),('independent_verification.json','verification.json')]:shutil.copyfile(run/a,RESULTS/'summary'/f'combined_degradation_{b}')
    for name in ['comparison','examples']:shutil.copyfile(run/f'{name}.png',RESULTS/'figures'/f'combined_degradation_{name}.png')
    mp=RESULTS/'summary/artifact_manifest.json';manifest=json.loads(mp.read_text())
    additions=[ROOT/'src/combined_degradations.py',ROOT/'src/20_combined_degradation_validation.py',ROOT/'src/21_analyze_combined_degradation.py',ROOT/'tests/test_combined_degradations.py',ROOT/'docs/COMBINED_DEGRADATION_PLAN.md',report_path]
    additions+=list((RESULTS/'summary').glob('combined_degradation_*'))+list((RESULTS/'figures').glob('combined_degradation_*'))
    for p in additions:manifest['files'][str(p.relative_to(ROOT))]=digest(p)
    for p in manifest['files']:manifest['files'][p]=digest(ROOT/p)
    manifest['files']=dict(sorted(manifest['files'].items()));manifest['last_updated']=datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat();manifest['combined_degradation']=dict(run=str(run.relative_to(ROOT)),inference_only=True,new_test_evaluation=False)
    save_json(mp,manifest);print('Audited/exported:',report_path,flush=True)
    for r in summary:
        if int(r['seed'])==42:print(r,flush=True)


if __name__=='__main__':main()
