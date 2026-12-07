"""Build revised paper tables and standalone Plotly/linked SVG figures.

All values come from machine-readable direction-1 results. Seed-pair ranges
are descriptive and are not treated as independent confidence intervals.
The SVG companion uses the repository's existing vector rendering primitives.
"""
import json
import re
from statistics import mean

from svg import SVG

import plotly.graph_objects as go
from plotly.subplots import make_subplots

CONDITIONS=['all','winner','random_one','all_rate']
LABELS={'all':'All selected','winner':'Winner only','random_one':'Random one','all_rate':'All, alpha/M'}
COLORS={'all':'#D55E00','winner':'#0072B2','random_one':'#009E73','all_rate':'#8B5AA5'}


def summarize_experiment(data):
    result=[]
    for m in sorted({r['top_m'] for r in data['runs']}):
        for c in CONDITIONS:
            runs=[r for r in data['runs'] if r['top_m']==m and r['condition']==c]
            endpoints=[r['trajectory'][-1] for r in runs]
            pairs=[p for p in data['pairwise'] if p['top_m']==m and p['condition']==c and p['step']==data['configuration']['steps']]
            def stat(values):
                if any(v is None for v in values):
                    return {'mean':None,'min':None,'max':None,'values':values}
                return {'mean':mean(values),'min':min(values),'max':max(values),'values':values}
            result.append({'top_m':m,'condition':c,'n_seeds':len(runs),'seeds':[r['seed'] for r in runs],
                'sibling_iou':stat([r['sibling']['heldout_symmetric_all_source_mass_iou'] for r in endpoints]),
                'sibling_conditional_iou':stat([r['sibling']['heldout_symmetric_weighted_iou'] for r in endpoints]),
                'severe_fraction':stat([r['discovery_collision_graphs']['0.95']['eligible_feature_fraction_involved'] for r in endpoints]),
                'top1_ari':stat([p['score_top1_ari'] for p in pairs]),
                'nearest_iou':stat([p['nearest']['heldout_symmetric_all_source_mass_iou'] for p in pairs]),
                'hungarian_iou':stat([p['hungarian']['heldout_symmetric_all_source_mass_iou'] for p in pairs]),
                'score_occupied':stat([r['score_occupancy']['occupied'] for r in endpoints]),
                'eligible_score_mass':stat([r['sibling']['left_to_right_heldout']['eligible_firing_mass_fraction'] for r in endpoints]),
                'center_update_events':stat([r['cumulative_center_update_events'] for r in endpoints]),
                'assigned_weight':stat([r['cumulative_assigned_weight'] for r in endpoints]),
            })
    return result


def svg_lines(path,title,panels):
    width=420*len(panels);height=340
    fig=SVG(width,height,title,'Descriptive seed means; no independence or significance implied.')
    fig.text(24,30,title,cls='title')
    for pi,panel in enumerate(panels):
        left=55+pi*420;top=78;pw=325;ph=190
        xmax=max(max(s['x']) for s in panel['series'])
        fig.text(left,58,panel['title'],cls='paneltitle')
        for tick in [0,.25,.5,.75,1]:
            y=top+ph*(1-tick);fig.line(left,y,left+pw,y,stroke='#DCE1E5');fig.text(left-8,y+4,f'{tick:g}',anchor='end',cls='axis')
        ticks=sorted({x for s in panel['series'] for x in s['x']})
        if len(ticks)>5:ticks=[ticks[0],ticks[len(ticks)//2],ticks[-1]]
        for x in ticks:
            xp=left+pw*x/max(xmax,1);fig.text(xp,top+ph+18,str(x),anchor='middle',cls='axis')
        for s in panel['series']:
            points=[(left+pw*x/max(xmax,1),top+ph*(1-y)) for x,y in zip(s['x'],s['y'])]
            fig.polyline(points,COLORS[s['condition']])
            for x,y in points:fig.circle(x,y,3,COLORS[s['condition']])
        fig.text(left+pw/2,top+ph+37,panel['xlabel'],anchor='middle',cls='axis')
    for ci,c in enumerate(CONDITIONS):
        x=35+ci*190
        fig.line(x,324,x+20,324,stroke=COLORS[c],width=3);fig.text(x+26,328,LABELS[c],cls='axis')
    fig.parts.append('</svg>');path.write_text('\n'.join(fig.parts))


def plotly_panels(path,title,panels):
    fig=make_subplots(rows=1,cols=len(panels),subplot_titles=[p['title'] for p in panels])
    for i,p in enumerate(panels):
        for s in p['series']:
            fig.add_trace(go.Scatter(x=s['x'],y=s['y'],mode='lines+markers',name=LABELS[s['condition']],legendgroup=s['condition'],showlegend=i==0,line={'color':COLORS[s['condition']]}),row=1,col=i+1)
        fig.update_xaxes(title_text=p['xlabel'],row=1,col=i+1)
        fig.update_yaxes(range=[0,1],row=1,col=i+1)
    fig.update_layout(title=title,template='plotly_white',height=450,width=420*len(panels),legend={'orientation':'h'})
    fig.write_html(path,include_plotlyjs=True,full_html=True)


def selection_supplement(template, manifests):
    """Render Appendix C from the two frozen article manifests."""
    introduction = template.split('\n## Train\n', 1)[0].rstrip()
    parts = [introduction]
    for split in ('train', 'validation', 'test'):
        gpt2 = manifests['gpt2']['splits'][split]['documents']
        qwen = manifests['qwen']['splits'][split]['documents']
        rows = [
            f'## {split.title()}\n',
            '| Order | Source rows, inclusive | GPT-2 windows | Qwen windows | Normalized article SHA-256 |',
            '|---|---|---:|---:|---|',
        ]
        for order, (first, second) in enumerate(zip(gpt2, qwen, strict=True), 1):
            indices = first['source_rows']
            identity = first['article_text_hash']
            if indices != second['source_rows'] or identity != second['article_text_hash']:
                raise ValueError(f'The two article manifests disagree for {split} document {order}')
            rows.append(f'| {order} | {indices[0]}–{indices[-1]} | '
                        f'{first["n_windows"]} | {second["n_windows"]} | `{identity}` |')
        parts.append('\n'.join(rows))
    return '\n\n'.join(parts) + '\n'


def build(load, out, manuscript_dir, manifests):
    figures = out / 'figures'
    figures.mkdir(exist_ok=True, parents=True)
    tables_dir = out / 'tables'
    tables_dir.mkdir(exist_ok=True)
    historical=load('historical_repaired_crossfit.json')
    raw={name:load(f'{directory}/results.json') for name,directory in {
        'real_pilot':'real_pilot', 'real_followup_seeds':'real_followup_matched_threads',
        'real_width3072':'real_width3072', 'synthetic':'synthetic',
        'fresh_layer6':'fresh_layer6', 'fresh_layer8':'fresh_layer8'}.items()}
    summaries={name:summarize_experiment(data) for name,data in raw.items()}
    hist=[]
    for c in ['all','winner']:
        runs=[r for r in historical['runs'] if r['center_update']==c]
        within=[r for r in historical['within'] if r['center_update']==c]
        pairs=[p for p in historical['pairwise'] if p['left']['center_update']==c]
        hist.append({'condition':c,'n_seeds':len(runs),
            'score_nmse':mean(r['score_reconstruction']['reconstruction_nmse'] for r in runs),
            'score_centered_fvu':mean(r['score_reconstruction']['centered_fvu'] for r in runs),
            'sibling_iou':mean(r['nearest_sibling']['heldout_symmetric_all_source_mass_iou'] for r in within),
            'top1_ari':mean(p['score_top1_ari'] for p in pairs),'top1_ami':mean(p['score_top1_ami'] for p in pairs),
            'nearest_iou':mean(p['nearest']['heldout_symmetric_all_source_mass_iou'] for p in pairs),
            'hungarian_iou':mean(p['hungarian']['heldout_symmetric_all_source_mass_iou'] for p in pairs),
            'reciprocity':mean(p['nearest']['match_diagnostics']['symmetric_reciprocal_fraction'] for p in pairs)})
    decoder_data=load('full_decoder_summary.json')
    decoder=decoder_data['summary']
    for row in decoder:
        runs=[r for r in decoder_data['runs'] if r['condition']==row['condition']]
        row['initial_nmse_values']=[r['trajectory'][0]['reconstruction']['nmse'] for r in runs]
        row['initial_nmse']=mean(row['initial_nmse_values'])
        row['worse_than_initialization']=sum(r['trajectory'][-1]['reconstruction']['nmse']>r['trajectory'][0]['reconstruction']['nmse'] for r in runs)
    from summarize_cross_model import build as build_cross_model
    cross_model, cross_table, cross_report = build_cross_model(load, manifests, figures)
    (tables_dir / 'cross_model.md').write_text(cross_report, encoding='utf-8')
    cross_detail=cross_report.split('## GPT2, block 6',1)[1].split('## Interpretation limits',1)[0]
    cross_detail='### A.1 GPT2, block 6'+cross_detail
    for index,heading in enumerate(['GPT2, block 8','QWEN, block 13','QWEN, block 17'],2):
        cross_detail=cross_detail.replace('## '+heading,f'### A.{index} '+heading)
    # Use reader-facing condition names in the manuscript appendix.
    for raw_label, paper_label in {'natural_random_one': 'Random one', 'natural_all_rate': 'Slower shared', 'natural_winner': 'Winner', 'natural_all': 'Shared', 'transplanted_winner': 'Matched falloff: winner', 'transplanted_all': 'Matched falloff: shared', 'uniform_winner': 'Matched uniform: winner', 'uniform_all': 'Matched uniform: shared'}.items():
        cross_detail=cross_detail.replace(raw_label,paper_label)
    cross_detail=cross_detail.replace("| natural |", "| Natural |").replace("| uniform |", "| Matched uniform |").replace("| transplanted |", "| Matched falloff |").replace("GPT2, block", "GPT-2, block").replace("QWEN, block", "Qwen2.5-0.5B, block")
    fig=SVG(1060,400,'Cross-model paired differences','Five seed points per contrast; descriptive means, not confidence intervals.')
    fig.text(24,30,'Shared-minus-winner sibling IoU across models and depths',cls='title')
    colors=['#D55E00','#0072B2','#009E73']
    for tick in [0,.1,.2,.3,.4,.5]:
        y=300-440*tick;fig.line(55,y,1035,y,stroke='#DCE1E5');fig.text(45,y+4,f'{tick:.1f}',anchor='end',cls='axis')
    for ci,case in enumerate(cross_model['cases']):
        for ri,row in enumerate(case['paired_differences']):
            x=85+ci*240+ri*56;v=row['difference']['mean']
            fig.rect(x,300-440*v,40,440*v,colors[ri])
            for si,value in enumerate(row['difference']['values']):fig.circle(x+8+si*6,300-440*value,3,'#222222')
            fig.text(x+20,290-440*max(row['difference']['values']),f'{v:.3f}',anchor='middle',cls='value')
        fig.text(160+ci*240,325,f'{case["model"].upper()} block {case["layer"]}',anchor='middle',cls='axis')
    for i,label in enumerate(['Natural','Matched uniform','Matched falloff']):
        fig.rect(90+300*i,355,15,15,colors[i]);fig.text(112+300*i,368,label,cls='axis')
    fig.parts.append('</svg>');(figures/'cross_model.svg').write_text('\n'.join(fig.parts))
    from summarize_matched_null import build as build_matched_null
    matched_null,matched_table,null_table=build_matched_null(load, figures)
    tables={'historical_reanalysis':hist, 'full_decoder':decoder, 'cross_model':cross_model, 'matched_null':matched_null, **summaries}
    (tables_dir/'direction1_results.json').write_text(json.dumps(tables,indent=2)+'\n')
    historical_table='| Metric | All selected | Winner only |\n|---|---:|---:|\n'
    for key,label in [('score_nmse','Reconstruction NMSE'),('score_centered_fvu','Centered FVU'),
                      ('nearest_iou','Nearest support IoU'),('hungarian_iou','Hungarian support IoU'),
                      ('sibling_iou','Within-run sibling IoU'),('top1_ari','Top-1 ARI'),
                      ('top1_ami','Top-1 AMI'),('reciprocity','Nearest reciprocity')]:
        historical_table+=f'| {label} | {hist[0][key]:.4f} | {hist[1][key]:.4f} |\n'
    real_table='| Study | Update | Sibling IoU | Severe participation | Top-1 ARI | Eligible score mass |\n|---|---|---:|---:|---:|---:|\n'
    for name,label in [('real_pilot','K=256, pilot (3 seeds)'),('real_followup_seeds','K=256, follow-up (5 seeds)'),('real_width3072','K=3072 (3 seeds)')]:
        for r in summaries[name]:
            real_table+=(f'| {label} | {LABELS[r["condition"]]} | {r["sibling_iou"]["mean"]:.3f} | '
                         f'{100*r["severe_fraction"]["mean"]:.1f}% | {r["top1_ari"]["mean"]:.3f} | '
                         f'{100*r["eligible_score_mass"]["mean"]:.1f}% |\n')
    synthetic_table='| Update | Sibling IoU | Severe participation | Top-1 ARI |\n|---|---:|---:|---:|\n'
    for r in summaries['synthetic']:
        if r['top_m']==8:
            synthetic_table+=(f'| {LABELS[r["condition"]]} | {r["sibling_iou"]["mean"]:.3f} | '
                              f'{100*r["severe_fraction"]["mean"]:.1f}% | {r["top1_ari"]["mean"]:.3f} |\n')
    fresh_table='| Layer | Update | Sibling IoU | Severe participation | Top-1 ARI | Eligible score mass |\n|---|---|---:|---:|---:|---:|\n'
    for layer in [6,8]:
        for r in summaries[f'fresh_layer{layer}']:
            fresh_table+=(f'| {layer} | {LABELS[r["condition"]]} | {r["sibling_iou"]["mean"]:.3f} | '
                          f'{100*r["severe_fraction"]["mean"]:.1f}% | {r["top1_ari"]["mean"]:.3f} | '
                          f'{100*r["eligible_score_mass"]["mean"]:.1f}% |\n')
    decoder_table='| Update | Initial NMSE mean | Final NMSE mean | Final NMSE seed range | Worse than initialization | Centered FVU | Sibling IoU | Top-1 ARI |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in decoder:
        decoder_table+=(f'| {LABELS[r["condition"]]} | {r["initial_nmse"]:.3f} | {r["nmse"]:.3f} | '
                        f'{min(r["nmse_values"]):.3f}–{max(r["nmse_values"]):.3f} | '
                        f'{r["worse_than_initialization"]}/3 | {r["centered_fvu"]:.3f} | {r["sibling_iou"]:.3f} | {r["top1_ari"]:.3f} |\n')
    text=(manuscript_dir/'PAPER.md').read_text(encoding='utf-8')
    for tag,table in [('CROSS_MODEL_TABLE',cross_table),('CROSS_MODEL_DETAIL',cross_detail),('HISTORICAL_TABLE',historical_table),('REAL_TABLE',real_table),('SYNTHETIC_TABLE',synthetic_table),('FRESH_TABLE',fresh_table),('DECODER_TABLE',decoder_table),('MATCHED_TABLE',matched_table),('NULL_TABLE',null_table)]:
        replacement=f'<!-- BEGIN {tag} -->\n{table}<!-- END {tag} -->'
        placeholder='{{'+tag+'}}'
        if placeholder in text:
            text=text.replace(placeholder,replacement)
        else:
            pattern=f'<!-- BEGIN {tag} -->.*?<!-- END {tag} -->'
            if not re.search(pattern,text,re.S):raise ValueError(f'Missing paper table marker: {tag}')
            text=re.sub(pattern,lambda _:replacement,text,flags=re.S)
        if tag != 'CROSS_MODEL_DETAIL':
            (tables_dir / f'{tag.lower()}.md').write_text(table, encoding='utf-8')
    (out/'PAPER.md').write_text(text, encoding='utf-8')
    selection = (manuscript_dir/'DATA_SELECTION.md').read_text(encoding='utf-8')
    (out/'DATA_SELECTION.md').write_text(selection_supplement(selection, manifests), encoding='utf-8')

    panels=[]
    for name,title in [('real_pilot','K=256, pilot seeds 0–2'),('real_followup_seeds','K=256, follow-up seeds 3–7'),('real_width3072','K=3072, seeds 0–2')]:
        series=[]
        for c in CONDITIONS:
            rs=[r for r in raw[name]['runs'] if r['condition']==c]
            steps=[r['optimizer_updates'] for r in rs[0]['trajectory']]
            ys=[mean(r['trajectory'][i]['sibling']['heldout_symmetric_all_source_mass_iou'] for r in rs) for i in range(len(steps))]
            series.append({'condition':c,'x':steps,'y':ys})
        panels.append({'title':title,'series':series,'xlabel':'Center-update steps'})
    svg_lines(figures/'control_trajectories.svg','Within-run support aliasing on held-out activations',panels)
    plotly_panels(figures/'control_trajectories.html','Within-run sibling IoU: all source mass',panels)
    panels=[]
    for metric,title in [('sibling_iou','Within-run sibling IoU'),('top1_ari','Cross-seed top-1 ARI')]:
        series=[]
        for c in CONDITIONS:
            rows=[r for r in summaries['synthetic'] if r['condition']==c]
            series.append({'condition':c,'x':[r['top_m'] for r in rows],'y':[r[metric]['mean'] for r in rows]})
        panels.append({'title':title,'series':series,'xlabel':'Routing multiplicity M'})
    svg_lines(figures/'synthetic_boundary.svg','Synthetic control: lower aliasing need not raise ARI',panels)
    plotly_panels(figures/'synthetic_boundary.html','Synthetic mechanism boundary',panels)
    panels=[]
    for layer in [6,8]:
        series=[]
        for c in CONDITIONS:
            rs=[r for r in raw[f'fresh_layer{layer}']['runs'] if r['condition']==c]
            steps=[r['optimizer_updates'] for r in rs[0]['trajectory']]
            ys=[mean(r['trajectory'][i]['sibling']['heldout_symmetric_all_source_mass_iou'] for r in rs) for i in range(len(steps))]
            series.append({'condition':c,'x':steps,'y':ys})
        panels.append({'title':f'GPT-2 block {layer}, new source splits','series':series,'xlabel':'Center-update steps'})
    svg_lines(figures/'fresh_replication.svg','Earlier shuffled-row extraction: two-layer routing results',panels)
    plotly_panels(figures/'fresh_replication.html','Earlier shuffled-row extraction: sibling IoU',panels)
    # Historical comparison uses categorical bars, with numeric data also in tables.
    fig=SVG(850,330,'Repaired historical evaluation','Three seeds per condition; all-source mass support scores.')
    fig.text(24,30,'Historical checkpoints: repaired evaluation',cls='title')
    keys=[('nearest_iou','Cross-run IoU'),('sibling_iou','Sibling IoU'),('top1_ari','Top-1 ARI'),('reciprocity','Reciprocity')]
    for tick in [0,.25,.5,.75,1]:
        y=75+190*(1-tick);fig.line(55,y,820,y,stroke='#DCE1E5');fig.text(45,y+4,str(tick),anchor='end',cls='axis')
    for i,(key,label) in enumerate(keys):
        for ci,r in enumerate(hist):
            x=80+i*190+ci*62;v=r[key]
            fig.rect(x,75+190*(1-v),48,190*v,COLORS[r['condition']]);fig.text(x+24,70+190*(1-v),f'{v:.3f}',anchor='middle',cls='value')
        fig.text(130+i*190,285,label,anchor='middle',cls='axis')
    fig.text(80,315,'Orange: all selected; blue: winner only. Discovery 120K–200K; scoring 200K–300K.',cls='axis')
    fig.parts.append('</svg>');(figures/'repaired_stability.svg').write_text('\n'.join(fig.parts))
    return tables
