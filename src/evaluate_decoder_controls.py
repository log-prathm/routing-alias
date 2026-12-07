"""Merge three full-decoder controls and independently match saved endpoints."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from run_routing_mechanism import routes, compare
from run_decoder_controls import reconstruction_metrics
from gsd_historical.model_io import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--val-path', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    directories=[args.run_dir/f'full_decoder_seed{s}' for s in [0,1,2]]
    studies=[json.loads((p/'results.json').read_text()) for p in directories]
    reference={k:v for k,v in studies[0]['configuration'].items() if k not in ['seeds','out_dir']}
    assert all({k:v for k,v in s['configuration'].items() if k not in ['seeds','out_dir']}==reference for s in studies)
    config=studies[0]['configuration'];n=config['eval_rows']
    val=np.load(args.val_path,mmap_mode='r')
    discovery=torch.from_numpy(np.array(val[120000:120000+n],dtype=np.float32))*config['scale']
    score=torch.from_numpy(np.array(val[200000:200000+n],dtype=np.float32))*config['scale']
    runs=[r for s in studies for r in s['runs']]
    result={'schema_version':1,'configuration':reference,'source_studies':[str(p.relative_to(args.run_dir)/'results.json') for p in directories],
            'runs':runs,'pairwise':[],'summary':[],'validation':'independently loaded fixed endpoints; no best-checkpoint selection'}
    for condition in config['conditions']:
        cache={}
        for seed,path in enumerate(directories):
            cp=path/f'{condition}_seed{seed}_updates{config["steps"]}.pt'
            model,ckpt=load_model(cp,'cpu')
            assert ckpt['optimizer_updates']==config['steps'] and ckpt['checkpoint_selection']=='fixed_optimizer_updates'
            variance=model.lv.detach().clamp(*model.lv_clamp).exp()[0]
            cache[seed]=(routes(discovery,model.mu,variance,model.top_m,model.tau),
                         routes(score,model.mu,variance,model.top_m,model.tau))
            # Re-evaluate the complete score slice after loading the snapshot.
            assert all(torch.isfinite(p).all() for p in model.parameters())
            reloaded=reconstruction_metrics(model,score)
            recorded=next(r for r in runs if r['seed']==seed and r['condition']==condition)['trajectory'][-1]['reconstruction']
            assert abs(reloaded['nmse']-recorded['nmse'])<1e-6
        pairs=[]
        for a,b in combinations(range(3),2):
            item={'condition':condition,'seeds':[a,b],**compare(cache[a],cache[b],20)}
            pairs.append(item);result['pairwise'].append(item)
        selected=[r for r in runs if r['condition']==condition]
        endpoints=[r['trajectory'][-1] for r in selected]
        maintenance=[q for r in selected for q in r['qr_audit']]
        row={'condition':condition,'n_seeds':3,
             'nmse_values':[r['reconstruction']['nmse'] for r in endpoints],
             'centered_fvu_values':[r['reconstruction']['centered_fvu'] for r in endpoints],
             'sibling_iou_values':[r['sibling']['heldout_symmetric_all_source_mass_iou'] for r in endpoints],
             'severe_fraction_values':[r['discovery_collision_graphs']['0.95']['eligible_feature_fraction_involved'] for r in endpoints],
             'top1_ari_values':[p['score_top1_ari'] for p in pairs],
             'qr_legacy_jump_mean':mean(q['legacy_reconstruction_jump_nmse'] for q in maintenance),
             'qr_legacy_jump_max':max(q['legacy_reconstruction_jump_nmse'] for q in maintenance),
             'qr_compensated_jump_max':max(q['compensated_reconstruction_jump_nmse'] for q in maintenance),
             'qr_largest_sse_increase':max(q['after_nmse']-q['before_nmse'] for q in maintenance)}
        for key in ['nmse','centered_fvu','sibling_iou','severe_fraction','top1_ari']:
            row[key]=mean(row[key+'_values'])
        result['summary'].append(row)
        print(json.dumps(row),flush=True)
    out=args.run_dir/'full_decoder_summary.json'
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
