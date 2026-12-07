"""Summarize all prespecified model/layer cases without dropping reversals."""
from statistics import mean
import numpy as np
import plotly.graph_objects as go

def stats(x):return {'mean':mean(x),'min':min(x),'max':max(x),'values':x}

def build(load, caches, figures):
    cases=[];table='| Model / block | Natural shared / winner IoU | Matched uniform shared / winner | Matched falloff shared / winner | Positive matched differences |\n|---|---:|---:|---:|---:|\n'
    for model,layer in [('gpt2',6),('gpt2',8),('qwen',13),('qwen',17)]:
        path=f'cross_model/{model}_layer{layer}'
        e=load(f'{path}/evaluated.json');study=load(f'{path}/results.json')
        assert len(e['runs'])==40 and len(e['null'])==10
        rows=[];differences=[];null=[]
        for c in sorted({r['condition'] for r in e['runs']}):
            r=sorted([r for r in e['runs'] if r['condition']==c],key=lambda r:r['seed'])
            z=[r['trajectory'][-1] for r in study['runs'] if r['condition']==c]
            rows.append({'condition':c,'seeds':[x['seed'] for x in r],'iou':stats([x['tie_average'] for x in r]),
                         'legacy_iou':stats([x['legacy_first_maximum'] for x in r]),'eligible_mass':stats([x['eligible_mass'] for x in r]),
                         'severe_fraction':stats([x['discovery_collision_graphs']['0.95']['eligible_feature_fraction_involved'] for x in z]),
                         'top1_ari':stats([x['score_top1_ari'] for x in study['pairwise'] if x['condition']==c])})
        by={r['condition']:r for r in rows}
        for rule in ['natural','uniform','transplanted']:
            d=[a-b for a,b in zip(by[rule+'_all']['iou']['values'],by[rule+'_winner']['iou']['values'])]
            differences.append({'rule':rule,'difference':stats(d),'positive':sum(x>0 for x in d)})
        for c in ['natural_all','natural_winner']:
            rs=[r for r in e['null'] if r['condition']==c]
            checks=[]
            for r in rs:
                m={s:mean(z['iou'] for z in r['mixing'] if z['sweeps']==s) for s in [20,40]}
                checks.append({'seed':r['seed'],'mean20':m[20],'mean40':m[40],'abs_drift':abs(m[20]-m[40]),'null_sd':float(np.std(r['values'],ddof=1))})
            null.append({'condition':c,'observed':stats([r['observed'] for r in rs]),'null_mean':stats([r['mean'] for r in rs]),
                         'exceedances':[r['exceedances'] for r in rs],'n_replicates_each':[len(r['values']) for r in rs],'mixing':checks})
        case={'model':model,'layer':layer,'conditions':rows,'paired_differences':differences,'null':null}
        cases.append(case)
        formatted=[]
        for rule in ['natural','uniform','transplanted']:formatted.append(f'{by[rule+"_all"]["iou"]["mean"]:.3f} / {by[rule+"_winner"]["iou"]["mean"]:.3f}')
        table+=f'| {model.upper()} / {layer} | '+ ' | '.join(formatted)+f' | {sum(d["positive"] for d in differences if d["rule"]!="natural")} / 10 |\n'
    docs={}
    for split in ['train','validation','test']:
        sets={name:{d['title_hash'] for d in caches[name]['splits'][split]['documents']} for name in caches}
        docs[split]={'gpt2_articles':len(sets['gpt2']),'qwen_articles':len(sets['qwen']),
                     'shared_articles':len(sets['gpt2']&sets['qwen']),'article_jaccard':len(sets['gpt2']&sets['qwen'])/len(sets['gpt2']|sets['qwen'])}
    result={'schema_version':1,'metric':'all-source-mass heldout sibling IoU averaged over exact discovery-maximizing ties',
            'cases':cases,'document_overlap_between_models':docs,
            'scope':'One fixed document sample per model; router-only; paired depth fractions, not equal capacity or semantic equivalence.'}
    report='# Cross-model results\n\n'+table+'\nThese are five-seed descriptive means. The last column counts positive shared-minus-winner differences across the two matched designs, five seeds each. It is not a significance test.\n\n'
    for case in cases:
        report+=f'## {case["model"].upper()}, block {case["layer"]}\n\n| Arm | Sibling IoU | Eligible mass | Top-1 ARI | Severe participation |\n|---|---:|---:|---:|---:|\n'
        for r in case['conditions']:report+=f'| {r["condition"]} | {r["iou"]["mean"]:.4f} | {100*r["eligible_mass"]["mean"]:.2f}% | {r["top1_ari"]["mean"]:.4f} | {100*r["severe_fraction"]["mean"]:.1f}% |\n'
        report+='\n| Contrast | Mean difference | Seed range | Positive seeds |\n|---|---:|---:|---:|\n'
        for r in case['paired_differences']:
            d=r['difference'];report+=f'| {r["rule"]} | {d["mean"]:.4f} | {d["min"]:.4f}–{d["max"]:.4f} | {r["positive"]}/5 |\n'
        report+='\n| Natural arm | Observed mean | Null mean | Exceedances per checkpoint |\n|---|---:|---:|---|\n'
        for r in case['null']:report+=f'| {r["condition"]} | {r["observed"]["mean"]:.4f} | {r["null_mean"]["mean"]:.5f} | {r["exceedances"]}, each out of 99 |\n'
        report+='\n'
    report+='## Interpretation limits\n\nAll eight arms and both depths are retained. The check uses GPT-2 base and Qwen2.5-0.5B base, document-contained 128-token windows, no added BOS/chat template, and fixed first-window sampling capped at four per article. There are no decoder-fidelity or functional-intervention results here. Nominal update budgets are matched; target geometry and dependence are not. The occupancy null does not preserve geometry or document dependence, and finite-time mixing diagnostics do not prove stationarity. Initialization variation does not estimate corpus-level uncertainty. Different tokenizers, dimensions and model sizes prevent treating absolute IoUs as a performance ranking.\n'
    fig=go.Figure()
    for rule,label in [('natural','Natural'),('uniform','Matched uniform'),('transplanted','Matched falloff')]:
        fig.add_trace(go.Bar(name=label,x=[f'{c["model"]} block {c["layer"]}' for c in cases],y=[next(d['difference']['mean'] for d in c['paired_differences'] if d['rule']==rule) for c in cases]))
    fig.update_layout(template='plotly_white',title='Shared-minus-winner sibling overlap: clean cross-model check',yaxis_title='Mean paired IoU difference',barmode='group')
    fig.write_html(figures/'cross_model.html', include_plotlyjs=True, full_html=True)
    return result, table, report
