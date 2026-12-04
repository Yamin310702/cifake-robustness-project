"""Audited two-question summaries, paired intervals and figures; no inference."""
import argparse
from datetime import datetime
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from common import ROOT, RESULTS, save_json
from research_comparison import CONDITIONS, GROUPS, RQ1, RQ2, PRIMARY, aggregate, bootstrap_scores
from test_statistics import write_csv
import numpy as np
from threadpoolctl import threadpool_limits

NAMES = dict(cnn='SmallCNN',mobilenet='MobileNetV3-Small',resnet18='ResNet18',efficientnet_b0='EfficientNet-B0',
             source_original='Custom original',blur_ce='Custom Gaussian CE',blur_consistency='Custom Gaussian + consistency')
GROUP_NAMES = dict(clean='Clean',jpeg='JPEG',gaussian='Gaussian',motion='Motion',defocus='Defocus',
                   gaussian_jpeg='Gaussian → JPEG',motion_jpeg='Motion → JPEG',defocus_jpeg='Defocus → JPEG',balanced_degraded='Balanced degraded')


def audit(run):
    config=json.loads((run/'config.json').read_text())
    a=np.load(run/'paired_predictions.npz',allow_pickle=False)
    labels,idx=a['labels'],a['original_train_indices']
    expected=np.load(ROOT/'data/split_indices_clean.npz',allow_pickle=False)['val_idx']
    assert np.array_equal(idx,expected) and np.array_equal(np.bincount(labels),[4766,5000])
    assert sha256((ROOT/'data/split_indices_clean.npz').read_bytes()).hexdigest()==config['clean_indices_sha256']
    rows=json.loads((run/'metrics.json').read_text())
    for r in rows:
        p=a[f'{r["model"]}__seed{r["seed"]}__{r["condition"]}']
        tn,fp,fn,tp=[int(np.sum((labels==y)&(p==v))) for y,v in [(0,0),(0,1),(1,0),(1,1)]]
        expected=[(tn+tp)/len(labels),.5*(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn)),tn/(tn+fp),tp/(tp+fn),float(np.mean(p==1))]
        np.testing.assert_allclose(expected,[r[k] for k in ['accuracy','macro_f1','fake_recall','real_recall','predicted_real_fraction']],rtol=0,atol=1e-12)
        assert r['confusion_matrix']==[[tn,fp],[fn,tp]]
        clean=a[f'{r["model"]}__seed{r["seed"]}__original']
        assert r['correct_to_incorrect']==int(np.sum((clean==labels)&(p!=labels)))
        assert r['incorrect_to_correct']==int(np.sum((clean!=labels)&(p==labels)))
    for p,h in config['protected_before_sha256'].items():assert sha256(Path(p).read_bytes()).hexdigest()==h,p
    return config,a,rows


def plot(summary,run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=GROUPS+['balanced_degraded']
    lookup={(r['model'],r['seed'],r['group']):r for r in summary}
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,metric in zip(axes,['accuracy','macro_f1']):
        values=np.array([[lookup[n,42,g][metric]*100 for n in RQ1] for g in groups])
        im=ax.imshow(values,vmin=35,vmax=100,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(5),['SmallCNN','MobileNet','ResNet18','EfficientNet','Custom'],rotation=35,ha='right')
        ax.set_yticks(range(len(groups)),[GROUP_NAMES[g] for g in groups]);ax.set_title(metric.replace('_',' ').title()+' (%)')
        for i in range(len(groups)):
            for j in range(5):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=9,color='white' if values[i,j]>80 else 'black')
    fig.colorbar(im,ax=axes,shrink=.75)
    fig.suptitle('RQ1: saved clean-trained pipelines — primary seed 42; exploratory validation')
    fig.savefig(run/'rq1_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
    x=np.arange(len(groups));width=.25
    for ax,metric in zip(axes,['accuracy','macro_f1']):
        for i,n in enumerate(RQ2):
            ax.bar(x+(i-1)*width,[100*lookup[n,42,g][metric] for g in groups],width,label=NAMES[n],color=['#274c6c','#df9546','#148f89'][i])
        ax.set_ylim(0,100);ax.set_ylabel(metric.replace('_',' ').title()+' (%)');ax.set_xticks(x,[GROUP_NAMES[g] for g in groups],rotation=20,ha='right');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.07),ncol=3,frameon=False)
    fig.suptitle('RQ2: custom CNN — original vs Gaussian CE vs Gaussian CE + consistency')
    fig.savefig(run/'rq2_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)


def table(summary,names,metric):
    lookup={(r['model'],r['seed'],r['group']):r for r in summary}
    out='| Condition group | '+' | '.join(NAMES[n] for n in names)+' |\n| --- | '+' | '.join('---:' for _ in names)+' |\n'
    for g in GROUPS+['balanced_degraded']:
        out+='| '+GROUP_NAMES[g]+' | '+' | '.join(f'{lookup[n,42,g][metric]:.2%}' if metric=='accuracy' else f'{lookup[n,42,g][metric]:.4f}' for n in names)+' |\n'
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    run=(args.run or Path(json.loads((RESULTS/'research_questions/latest_run.json').read_text())['run_directory'])).resolve()
    config,a,rows=audit(run)
    summary=[]
    for record in config['checkpoints']:
        n,s=record['model'],record['seed']
        chosen=[next(r for r in rows if r['model']==n and r['seed']==s and r['condition']==c['name']) for c in CONDITIONS]
        values={m:aggregate(np.array([r[m] for r in chosen])) for m in ['accuracy','macro_f1','fake_recall','real_recall','predicted_real_fraction']}
        for g in GROUPS+['balanced_degraded']:
            summary.append(dict(model=n,seed=s,group=g,**{m:float(v[g]) for m,v in values.items()}))
    write_csv(run/'group_summary.csv',summary)
    import torch
    training=[]
    for r in config['checkpoints']:
        checkpoint=torch.load(r['path'],map_location='cpu',weights_only=True)
        c=checkpoint['config']
        training.append(dict(model=r['model'],seed=r['seed'],selected_epoch=checkpoint.get('epoch',''),
            maximum_epochs=c['epochs'],patience=c['patience'],learning_rate=c['learning_rate'],batch_size=c['batch_size'],
            initialization='ImageNet; frozen backbone' if r['model'] in ['mobilenet','resnet18','efficientnet_b0'] else ('matched source checkpoint' if r['model'] in ['blur_ce','blur_consistency'] else 'random; all weights trained'),
            checkpoint_sha256=r['sha256']))
    write_csv(run/'training_metadata.csv',training)
    primary=np.stack([np.stack([a[f'{n}__seed42__{c["name"]}'] for c in CONDITIONS],axis=-1) for n in PRIMARY],axis=1)
    print('Bootstrapping 10,000 joint image resamples across seven primary pipelines / 37 conditions...',flush=True)
    with threadpool_limits(limits=4):points,draws=bootstrap_scores(a['labels'],primary)
    intervals=[]
    for rq,names in [('RQ1',RQ1),('RQ2',RQ2)]:
        family_size=len(list(combinations(names,2)))*len(points[0])
        for first,second in combinations(names,2):
            i,j=PRIMARY.index(first),PRIMARY.index(second)
            for metric,p,d in zip(['accuracy','macro_f1'],points,draws):
                for group in p:
                    sample=d[group][:,j]-d[group][:,i]
                    q=np.quantile(sample,[.025,.975,.05/(2*family_size),1-.05/(2*family_size)])
                    intervals.append(dict(question=rq,metric=metric,group=group,model=second,reference=first,difference=float(p[group][j]-p[group][i]),
                                          ci95_low=float(q[0]),ci95_high=float(q[1]),adjusted_low=float(q[2]),adjusted_high=float(q[3]),comparisons_per_metric=family_size,resamples=10000,bootstrap_seed=42))
    write_csv(run/'paired_intervals.csv',intervals)
    np.savez_compressed(run/'bootstrap_scores.npz',**{f'{metric}__{g}':v for metric,d in zip(['accuracy','macro_f1'],draws) for g,v in d.items()})
    variability=[]
    for name in dict.fromkeys(r['model'] for r in summary):
        for g in GROUPS+['balanced_degraded']:
            subset=[r for r in summary if r['model']==name and r['group']==g]
            variability.append(dict(model=name,group=g,seeds=len(subset),**{f'{m}_{stat}':float(np.mean([r[m] for r in subset])) if stat=='mean' else (float(np.std([r[m] for r in subset],ddof=1)) if len(subset)>1 else '') for m in ['accuracy','macro_f1'] for stat in ['mean','sample_sd']}))
    write_csv(run/'seed_variability.csv',variability)
    plot(summary,run)
    report='# Two research questions — completed validation experiments\n\n'
    report+='## မြန်မာလို အကျဉ်းချုပ်\n\n'
    report+='RQ1 မှာ မူလ clean images နဲ့ လေ့ကျင့်ထားတဲ့ model ငါးမျိုးကို နှိုင်းယှဉ်ပါတယ်။ RQ2 မှာ custom CNN တစ်ခုတည်းကို မူလ training၊ Gaussian blur training၊ blur + consistency training သုံးမျိုးနဲ့ နှိုင်းယှဉ်ပါတယ်။ Motion blur၊ defocus blur နဲ့ JPEG က ဒီ experiment မှာ evaluation အတွက် ဖြစ်ပါတယ်။\n\n'
    report+='Clean accuracy နဲ့ degraded accuracy ကို သီးခြားကြည့်ရပါမယ်။ Balanced degraded score က degradation အုပ်စု ခုနစ်ခုကို အလေးချိန်တူပေးထားတဲ့ ပျမ်းမျှဖြစ်ပြီး လက်တွေ့အသုံးပြုမှု accuracy ကို အာမခံတာ မဟုတ်ပါဘူး။ အောက်ပါရလဒ်တွေက validation ပေါ်က exploratory results ဖြစ်ပါတယ်။\n\n'
    report+='Same 9,766 cleaned CIFAKE validation rows, 37 conditions, 17 saved checkpoints, 629 model/seed/condition rows. Primary comparisons use seed 42. No retraining or new test evaluation.\n\n'
    report+='## RQ1: Which saved pipeline performs better?\n\n'+table(summary,RQ1,'accuracy')+'\nMacro-F1:\n\n'+table(summary,RQ1,'macro_f1')
    lookup={(r['model'],r['seed'],r['group']):r for r in summary}
    report+='\nDescriptive leaders (primary-seed macro-F1; not universal winner claims):\n\n'
    for g in GROUPS+['balanced_degraded']:
        order=sorted(RQ1,key=lambda n:lookup[n,42,g]['macro_f1'],reverse=True)
        report+=f'- {GROUP_NAMES[g]}: {NAMES[order[0]]} ({lookup[order[0],42,g]["macro_f1"]:.4f}); runner-up {NAMES[order[1]]} ({lookup[order[1],42,g]["macro_f1"]:.4f}).\n'
    report+='\nBalanced-degraded macro-F1, each original pipeline minus MobileNet:\n\n| Pipeline | Difference | 95% interval | Adjusted interval |\n| --- | ---: | --- | --- |\n'
    for r in intervals:
        if r['question']!='RQ1' or r['metric']!='macro_f1' or r['group']!='balanced_degraded' or 'mobilenet' not in [r['model'],r['reference']]:continue
        sign=1 if r['reference']=='mobilenet' else -1
        n=r['model'] if sign==1 else r['reference']
        low,high=(r['ci95_low'],r['ci95_high']) if sign==1 else (-r['ci95_high'],-r['ci95_low'])
        al,ah=(r['adjusted_low'],r['adjusted_high']) if sign==1 else (-r['adjusted_high'],-r['adjusted_low'])
        report+=f'| {NAMES[n]} | {sign*r["difference"]:+.4f} | [{low:+.4f}, {high:+.4f}] | [{al:+.4f}, {ah:+.4f}] |\n'
    report+='\n## RQ2: Can we improve the custom CNN?\n\n'+table(summary,RQ2,'accuracy')+'\nMacro-F1:\n\n'+table(summary,RQ2,'macro_f1')
    report+='\nConsistency minus Gaussian CE, primary-seed macro-F1:\n\n| Group | Difference | 95% interval | Adjusted interval |\n| --- | ---: | --- | --- |\n'
    for r in intervals:
        if r['question']=='RQ2' and r['metric']=='macro_f1' and r['model']=='blur_consistency' and r['reference']=='blur_ce':
            report+=f'| {GROUP_NAMES[r["group"]]} | {r["difference"]:+.4f} | [{r["ci95_low"]:+.4f}, {r["ci95_high"]:+.4f}] | [{r["adjusted_low"]:+.4f}, {r["adjusted_high"]:+.4f}] |\n'
    report+='\n## Training and interpretation\n\n'
    report+='| Pipeline | Initialization | Max epochs | Selected epoch (seed 42) | Learning rate |\n| --- | --- | ---: | ---: | ---: |\n'
    for r in training:
        if r['seed']==42:
            report+=f'| {NAMES[r["model"]]} | {r["initialization"]} | {r["maximum_epochs"]} | {r["selected_epoch"]} | {r["learning_rate"]} |\n'
    report+='\n'
    report+='RQ1 compares clean-trained saved pipelines: SmallCNN and custom CNN trained from scratch; MobileNet/ResNet18/EfficientNet-B0 use frozen ImageNet features and trained classification heads. Their preprocessing, architectures and training budgets differ, so these results do not isolate architecture alone. No new architecture training is required for this inference completion.\n\n'
    report+='RQ2 reuses completed matched adaptation: same custom architecture/source checkpoint per seed, all weights trainable, Adam 0.0001, batch 128 clean/blur pairs, at most 15 epochs, patience 5. Gaussian radii are sampled from 0.2–1.5; consistency adds 0.1 cosine feature distance and 0.1 symmetric KL. Both blur strategies share paired randomness. Validation loss selection balances clean/Gaussian conditions with at most 1 percentage point clean-accuracy drop; epoch 0 is eligible. A matched clean-continuation control was already run and retained epoch 0 for all three seeds; see the original adaptation report. Training with motion/defocus/JPEG or all corruptions together remains a separate future experiment.\n\n'
    report+='Selected epochs and stopping times differ between regimes. RQ2 therefore compares complete training/selection strategies and does not isolate a loss-term effect at identical epoch counts. ResNet/EfficientNet seed variation concerns frozen-backbone classifier heads, whereas custom-model seeds also vary the source network training.\n\n'
    report+='Each group averages its conditions. Balanced degraded gives each of seven degradation groups equal weight and excludes clean. Gaussian blur strength uses Pillow radius, motion uses synthetic line kernels, and defocus uses synthetic disk kernels; equal numerical strengths are not matched perceptual severities. Motion-only averages nine settings, while motion→JPEG uses only length 5, so compare compound to its matched blur controls in the separate compound report.\n\n'
    report+='All pairwise contrasts are saved, not only favorable ones. Paired image bootstrap uses 10,000 joint resamples with seed 42. Bonferroni intervals adjust 90 RQ1 or 27 RQ2 contrasts separately per metric. These multiplicity families are broader than earlier phase reports, so adjusted intervals can differ. Confidence intervals condition on the fixed selected models and validation images and do not capture checkpoint selection, seed variability or dataset shift. Available three-seed means/sample SDs are reported separately; SmallCNN and MobileNet are single-seed references.\n\n'
    report+='CSV accuracy differences and interval bounds are raw proportions (multiply by 100 for percentage points); macro-F1 differences use the raw 0–1 scale. Very stringent Bonferroni tail quantiles have limited Monte Carlo precision with 10,000 resamples.\n\n'
    report+='These are exploratory development results on previously used validation data. No new held-out evidence or real-camera robustness is claimed. CIFAKE mirror provenance and near-duplicates remain limitations. Original test artifacts, reports, source archives and all checkpoints were verified unchanged. Cached inference is distinguished from fresh missing-condition evaluation; all cached clean predictions are checked on the full partition, other cached conditions on 32 balanced rows, with full rerun after drift.\n\n'
    if (run/'resume.json').exists():
        recovery=json.loads((run/'resume.json').read_text())
        report+=f'Evaluation recovery: interrupted GPU work resumed from saved prediction arrays. Initial inference batch size {config["batch_size"]}; final resumed batch size {recovery["batch_size"]}, device {recovery["device"]}. Completed audited conditions were retained; full clean prediction equality remained required. Original and resumed evaluation code snapshots are kept in the run.\n\n'
        if recovery.get('frozen_transfer_heads_device')=='cpu':
            report+='For the final ResNet/EfficientNet inference path, frozen features are extracted on MPS and the small unchanged FP32 heads are evaluated on CPU. Full clean predictions for all three classifier seeds reproduce the original archives exactly; earlier GPU predictions are retained where already audited.\n\n'
        if (run/'recovery_history.json').exists():
            report+='Intermediate attempts also used batch size 64. Retained earlier predictions and the final batch-128 path are distinguished in the recovery trace (`recovery_history.json`, `recovery_logs/`) and prediction provenance archive. Device/version-dependent bitwise equality is not assumed for arbitrary future reruns.\n\n'
    report+=f'Run: `{run.relative_to(ROOT)}`. Protocol: [RESEARCH_QUESTIONS_PLAN.md](RESEARCH_QUESTIONS_PLAN.md).\n\n'
    report+='![RQ1 comparison](../results/figures/research_questions_rq1.png)\n\n![RQ2 comparison](../results/figures/research_questions_rq2.png)\n'
    (run/'REPORT.md').write_text(report)
    (ROOT/'docs/RESEARCH_QUESTIONS_RESULTS.md').write_text(report)
    shutil.copyfile(ROOT/'src/23_analyze_research_questions.py',run/'23_analyze_research_questions.py')
    verification=json.loads((run/'verification.json').read_text())
    verification.update(metric_rows_independently_recomputed=len(rows),paired_interval_rows=len(intervals),bootstrap_resamples=10000,primary_pipelines=len(PRIMARY))
    if (run/'resume.json').exists():verification['last_resume']=json.loads((run/'resume.json').read_text())
    save_json(run/'independent_verification.json',verification)
    exports={'condition_metrics.csv':'conditions.csv','group_summary.csv':'group_summary.csv','training_metadata.csv':'training_metadata.csv','seed_variability.csv':'seed_variability.csv','paired_intervals.csv':'intervals.csv','independent_verification.json':'verification.json'}
    for src,dst in exports.items():shutil.copyfile(run/src,RESULTS/'summary'/('research_questions_'+dst))
    for n in ['rq1','rq2']:shutil.copyfile(run/f'{n}_comparison.png',RESULTS/'figures'/f'research_questions_{n}.png')
    added=[ROOT/'src'/n for n in ['22_research_questions_validation.py','23_analyze_research_questions.py','research_comparison.py']]
    added += [ROOT/'tests/test_research_comparison.py']
    added += [ROOT/'docs'/n for n in ['RESEARCH_QUESTIONS_PLAN.md','RESEARCH_QUESTIONS_RESULTS.md']]
    added += list((RESULTS/'summary').glob('research_questions_*'))+list((RESULTS/'figures').glob('research_questions_*'))
    manifest_path=RESULTS/'summary/research_questions_artifact_manifest.json'
    save_json(manifest_path,dict(updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        files={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in added if p!=manifest_path},
        run=str(run),original_manifest_unchanged=True))
    print('Completed analysis:',run,flush=True)
    for rq,names in [('RQ1',RQ1),('RQ2',RQ2)]:
        print(rq,[(NAMES[n],round(lookup[n,42,'clean']['accuracy']*100,2),round(lookup[n,42,'balanced_degraded']['accuracy']*100,2),round(lookup[n,42,'balanced_degraded']['macro_f1'],4)) for n in names],flush=True)


if __name__=='__main__':main()
