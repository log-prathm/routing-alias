"""Build complete, descriptive summaries of the matched and null experiments."""
from statistics import mean
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from svg import SVG
import math


def stat(values):
    return {'mean':mean(values),'min':min(values),'max':max(values),'values':values}


def build(load, figures):
    data=load('matched_updates/results.json')
    matched=[];differences=[]
    for condition in ['natural_all','natural_winner','uniform_all','uniform_winner','transplanted_all','transplanted_winner']:
        runs=[r for r in data['runs'] if r['condition']==condition]
        endpoints=[r['trajectory'][-1] for r in runs]
        pairs=[r for r in data['pairwise'] if r['condition']==condition]
        row={'condition':condition,'seeds':[r['seed'] for r in runs],
             'sibling_iou':stat([r['sibling']['heldout_symmetric_all_source_mass_iou'] for r in endpoints]),
             'conditional_iou':stat([r['sibling']['heldout_symmetric_weighted_iou'] for r in endpoints]),
             'eligible_mass':stat([r['sibling']['left_to_right_heldout']['eligible_firing_mass_fraction'] for r in endpoints]),
             'severe_fraction':stat([r['discovery_collision_graphs']['0.95']['eligible_feature_fraction_involved'] for r in endpoints]),
             'top1_ari':stat([r['score_top1_ari'] for r in pairs]),
             'budgets':[r['budget'] for r in endpoints],
             'budget_checks':[r['paired_budget_checks'] for r in runs]}
        matched.append(row)
    for protocol in ['natural','uniform','transplanted']:
        a=next(r for r in matched if r['condition']==protocol+'_all')
        b=next(r for r in matched if r['condition']==protocol+'_winner')
        differences.append({'protocol':protocol,'seeds':a['seeds'],
                            'paired_sibling_difference':stat([x-y for x,y in zip(a['sibling_iou']['values'],b['sibling_iou']['values'])])})
    null=[]
    for condition in ['all','winner']:
        for seed in range(3):
            r=load(f'null_{condition}_seed{seed}/results.json')
            mix=[]
            for sweeps in [0,1,5,10,20,40]:
                entries=[z for z in r['mixing'] if z['sweeps']==sweeps]
                mix.append({'sweeps':sweeps,'heldout':stat([z['heldout']['all_source_iou'] for z in entries]),
                            'discovery':stat([z['discovery']['all_source_iou'] for z in entries]),
                            'edge_retention':stat([z['discovery_original_edge_retention'] for z in entries])})
            null.append({'condition':condition,'seed':seed,'n_replicates':len(r['replicates']),
                         **r['summary'],'observed_details':r['observed'],
                         'null_discovery_iou':stat([z['discovery']['all_source_iou'] for z in r['replicates']]),
                         'null_random_sibling_iou':stat([z['random_sibling_heldout']['all_source_iou'] for z in r['replicates']]),
                         'mixing':mix})
    result={'matched':matched,'paired_differences':differences,'null':null,
            'scope':'Descriptive seed means and occupancy-conditioned Monte Carlo references; no independent seed-pair intervals or exact population p-values.'}
    table='| Budget protocol | Shared sibling IoU | Winner sibling IoU | Paired difference range | Shared / winner eligible mass |\n|---|---:|---:|---:|---:|\n'
    labels={'natural':'Natural falloff-weighted','uniform':'Matched uniform weights','transplanted':'Matched falloff-weight multiset'}
    for diff in differences:
        name=diff['protocol'];a=next(r for r in matched if r['condition']==name+'_all');b=next(r for r in matched if r['condition']==name+'_winner');d=diff['paired_sibling_difference']
        table+=f'| {labels[name]} | {a["sibling_iou"]["mean"]:.3f} | {b["sibling_iou"]["mean"]:.3f} | {d["min"]:.3f}–{d["max"]:.3f} | {100*a["eligible_mass"]["mean"]:.1f}% / {100*b["eligible_mass"]["mean"]:.1f}% |\n'
    null_table='| Update | Seed | Observed sibling IoU | Null mean | Null 2.5–97.5% reference range | Exceedances / replicas |\n|---|---:|---:|---:|---:|---:|\n'
    for r in null:
        q=r['null_quantiles'];null_table+=f'| {r["condition"]} | {r["seed"]} | {r["observed"]:.4f} | {r["null_mean"]:.5f} | {q[0]:.5f}–{q[2]:.5f} | {r["exceedances"]} / {r["n_replicates"]} |\n'
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Equal-budget controls (five seeds)','Occupancy null (historical checkpoints)'])
    for arm,color in [('all','#D55E00'),('winner','#0072B2')]:
        rows=[r for r in matched if r['condition'].endswith('_'+arm)]
        fig.add_trace(go.Bar(x=[labels[r['condition'].rsplit('_',1)[0]] for r in rows],y=[r['sibling_iou']['mean'] for r in rows],name=arm,marker_color=color),row=1,col=1)
        rows=[r for r in null if r['condition']==arm]
        for kind,symbol in [('observed','circle'),('null_mean','x')]:
            fig.add_trace(go.Scatter(x=[f'{arm} seed {r["seed"]}' for r in rows],y=[r[kind] for r in rows],mode='markers',name=f'{arm}: {kind}',marker={'color':color,'symbol':symbol,'size':10}),row=1,col=2)
    fig.update_yaxes(title_text='Held-out sibling IoU',range=[0,1],row=1,col=1)
    fig.update_yaxes(title_text='Held-out sibling IoU (log scale)',type='log',row=1,col=2)
    fig.update_layout(template='plotly_white',height=490,width=1100,title='Matched budgets and occupancy-conditioned reference',legend={'orientation':'h'})
    fig.write_html(figures/'matched_null.html',include_plotlyjs=True,full_html=True)
    # Vector rendering reuses the paper's existing renderer; no raster conversion.
    svg=SVG(1100,400,'Matched budgets and occupancy null','Descriptive seed means; null is an occupancy-conditioned reference.')
    svg.text(25,30,'Matched budgets and occupancy-conditioned reference',cls='title')
    svg.text(55,60,'Matched controls: five-seed means',cls='paneltitle')
    svg.text(600,60,'Historical checkpoints: observed versus null',cls='paneltitle')
    for tick in [0,.25,.5,.75,1]:
        y=90+220*(1-tick);svg.line(55,y,510,y,stroke='#DCE1E5');svg.text(45,y+4,str(tick),anchor='end',cls='axis')
    for i,name in enumerate(['natural','uniform','transplanted']):
        for j,arm in enumerate(['all','winner']):
            r=next(r for r in matched if r['condition']==name+'_'+arm);v=r['sibling_iou']['mean'];x=85+i*150+j*48
            svg.rect(x,90+220*(1-v),38,220*v,'#D55E00' if arm=='all' else '#0072B2')
            svg.text(x+19,84+220*(1-v),f'{v:.3f}',anchor='middle',cls='axis')
        svg.text(130+i*150,333,{'natural':'Natural','uniform':'Equal uniform','transplanted':'Equal weights'}[name],anchor='middle',cls='axis')
    for tick in [.001,.01,.1,1]:
        y=90-220*math.log10(tick)/3;svg.line(620,y,1060,y,stroke='#DCE1E5');svg.text(610,y+4,str(tick),anchor='end',cls='axis')
    for i,r in enumerate(null):
        x=650+i*74;color='#D55E00' if r['condition']=='all' else '#0072B2'
        for key in ['observed','null_mean']:
            y=90-220*math.log10(r[key])/3
            if key=='observed':svg.circle(x,y,5,color)
            else:svg.line(x-5,y-5,x+5,y+5,stroke=color,width=2);svg.line(x-5,y+5,x+5,y-5,stroke=color,width=2)
        svg.text(x,333,('A' if r['condition']=='all' else 'W')+str(r['seed']),anchor='middle',cls='axis')
    svg.text(55,375,'Orange: shared; blue: winner. Right: dots observed; crosses null means; logarithmic axis.',cls='axis')
    svg.parts.append('</svg>');(figures/'matched_null.svg').write_text('\n'.join(svg.parts))
    return result,table,null_table
