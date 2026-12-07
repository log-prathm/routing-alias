"""Paired adaptive quotas isolate assignment populations under equal update budgets."""
import argparse
import json
import time
import hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
import torch
from routing_controls import select_center_updates
from run_routing_mechanism import encode, routes, summarize, compare, center_update


def quota_responsibilities(shared_idx, winner_idx, winner_weights, k, cap, rng, weighted):
    """Equal per-center occurrence count and weight multiset; no within-center replacement."""
    shared_ids=shared_idx.cpu().numpy();winner_ids=winner_idx[:,0].cpu().numpy()
    ww=winner_weights[:,0].cpu().numpy()
    a=np.zeros((len(shared_ids),k),dtype=np.float32);b=np.zeros_like(a)
    for j in range(k):
        sa=np.flatnonzero(np.any(shared_ids==j,axis=1));wb=np.flatnonzero(winner_ids==j)
        q=min(len(sa),len(wb),cap)
        if not q:continue
        sa=rng.choice(sa,q,replace=False);wb=rng.choice(wb,q,replace=False)
        weights=ww[wb] if weighted else np.ones(q,dtype=np.float32)
        a[sa,j]=weights;b[wb,j]=weights
    return torch.from_numpy(a),torch.from_numpy(b)


@torch.no_grad()
def responsibility_update(x,mu,r,alpha,variance):
    mass=r.sum(0);squares=r.square().sum(0);count=(r>0).sum(0)
    touched=mass>1e-6
    before=mu.clone()
    target=r.T@x
    mu[touched]=(1-alpha)*mu[touched]+alpha*target[touched]/mass[touched,None]
    mu.clamp_(-200,200)
    return {'counts':count,'mass':mass,'squares':squares,'touched':touched,
            'movement':float((((mu-before).square()/variance).sum(1).sqrt()).sum()),
            'target_reuse_fraction':float(((r>0).sum(1)>1).sum()/max(int(((r>0).sum(1)>0).sum()),1)),
            'events':int(touched.sum()),'exposures':int(count.sum())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train_path',type=Path,required=True)
    p.add_argument('--val_path',type=Path)
    p.add_argument('--discovery_path',type=Path)
    p.add_argument('--score_path',type=Path)
    p.add_argument('--source_manifest',type=Path)
    p.add_argument('--scale',type=float,default=.13160744819701173)
    p.add_argument('--include_reference_controls',action='store_true')
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--pool_indices',type=Path)
    p.add_argument('--out_dir',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(5)))
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    if args.out_dir.exists():raise ValueError('Use a fresh output directory')
    torch.set_num_threads(args.threads)
    scale=args.scale
    source_manifest_sha256 = None
    if args.discovery_path is not None or args.score_path is not None:
        if args.discovery_path is None or args.score_path is None or args.source_manifest is None:
            p.error('Separate sources require both evaluation paths and source_manifest')
        paths=[Path(args.train_path),args.discovery_path,args.score_path]
        if len({path.resolve() for path in paths})!=3:p.error('Require three distinct source files')
        manifest_bytes = args.source_manifest.read_bytes()
        source_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        manifest=json.loads(manifest_bytes)
        for path in paths:
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=manifest['sha256'].get(path.name):raise ValueError('Source hash mismatch')
        arrays=[np.load(path,mmap_mode='r') for path in paths]
        if [len(a) for a in arrays]!=[65536,8192,8192]:p.error('Require fixed 65536/8192/8192 source budgets')
        pool,discovery,score=[torch.from_numpy(np.array(a,dtype=np.float32))*scale for a in arrays]
    else:
        if args.val_path is None or args.pool_indices is None:
            p.error('Historical runs require val_path and pool_indices')
        ids=np.load(args.pool_indices)
        pool=torch.from_numpy(np.array(np.load(args.train_path,mmap_mode='r')[ids],dtype=np.float32))*scale
        val=np.load(args.val_path,mmap_mode='r')
        discovery=torch.from_numpy(np.array(val[120000:128192],dtype=np.float32))*scale
        score=torch.from_numpy(np.array(val[200000:208192],dtype=np.float32))*scale
    variance=pool.var(0).clamp_min(1e-6);k=256;m=8
    conditions=['natural_all','natural_winner','uniform_all','uniform_winner','transplanted_all','transplanted_winner']
    if args.include_reference_controls:conditions+=['natural_random_one','natural_all_rate']
    args.out_dir.mkdir(parents=True)
    result={'configuration':{**{key:str(v) if isinstance(v,Path) else v for key,v in vars(args).items()},
             'k':k,'top_m':m,'batch_size':512,'quota_cap':8,'alpha':.1,'scale':scale,'min_support':20},
            'protocol':args.protocol.name,'source_manifest_sha256':source_manifest_sha256,'protocol_sha256':hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest(),'runs':[],'pairwise':[]}
    saved={};started=time.time()
    for seed in args.seeds:
        init=pool[np.random.default_rng(seed).choice(len(pool),k,replace=False)].clone()
        mus={c:init.clone() for c in conditions}
        totals={c:{'events':0,'exposures':0,'weight_mass':0.,'weight_square_mass':0.,'whitened_movement':0.,'target_reuse_sum':0.} for c in conditions}
        checks={p:{'max_count_difference':0,'max_mass_difference':0.,'max_squared_mass_difference':0.,'touched_mismatches':0} for p in ['uniform','transplanted']}
        histories={c:[] for c in conditions};data_rng=np.random.default_rng(0)
        control_rng={p:np.random.default_rng(100000) for p in checks}
        random_route_rng=torch.Generator().manual_seed(100000)
        for step in range(args.steps+1):
            if step in {0,250,500,args.steps}:
                for c in conditions:
                    d=routes(discovery,mus[c],variance,m,.1);s=routes(score,mus[c],variance,m,.1)
                    histories[c].append({'optimizer_updates':step,**summarize(d,s,20),'budget':dict(totals[c])})
                    if step==args.steps:saved[(seed,c)]=(d,s)
                    torch.save({'mu':mus[c],'variance':variance,'seed':seed,'condition':c,'top_m':m,'optimizer_updates':step},args.out_dir/f'{c}_seed{seed}_step{step}.pt')
            if step==args.steps:break
            x=pool[data_rng.integers(len(pool),size=512)]
            encoded={c:encode(x,mu,variance,m,.1)[:2] for c,mu in mus.items()}
            responsibilities={}
            multipliers={c:1. for c in conditions}
            for c in [name for name in conditions if name.startswith('natural_')]:
                idx,w=encoded[c]
                idx,w,multipliers[c]=select_center_updates(idx,w,c.removeprefix('natural_'),random_route_rng)
                r=x.new_zeros((len(x),k));r.scatter_add_(1,idx,w);responsibilities[c]=r
            for pair in checks:
                a=pair+'_all';b=pair+'_winner'
                ra,rb=quota_responsibilities(encoded[a][0],encoded[b][0],encoded[b][1],k,8,control_rng[pair],pair=='transplanted')
                responsibilities[a]=ra;responsibilities[b]=rb
            diag={c:responsibility_update(x,mus[c],r,.1*multipliers[c],variance) for c,r in responsibilities.items()}
            for c,z in diag.items():
                totals[c]['events']+=z['events'];totals[c]['exposures']+=z['exposures']
                totals[c]['weight_mass']+=float(z['mass'].double().sum());totals[c]['weight_square_mass']+=float(z['squares'].double().sum())
                totals[c]['whitened_movement']+=z['movement'];totals[c]['target_reuse_sum']+=z['target_reuse_fraction']
            for pair,check in checks.items():
                a,b=diag[pair+'_all'],diag[pair+'_winner']
                for key,col in [('max_count_difference','counts'),('max_mass_difference','mass'),('max_squared_mass_difference','squares')]:
                    check[key]=max(check[key],float((a[col]-b[col]).abs().max()))
                check['touched_mismatches']+=int((a['touched']!=b['touched']).sum())
                assert torch.equal(a['counts'],b['counts']) and torch.equal(a['touched'],b['touched'])
                torch.testing.assert_close(a['mass'],b['mass'],rtol=2e-6,atol=1e-8)
                torch.testing.assert_close(a['squares'],b['squares'],rtol=2e-6,atol=1e-8)
        for c in conditions:
            result['runs'].append({'seed':seed,'condition':c,'trajectory':histories[c],
                                   'paired_budget_checks':checks.get(c.rsplit('_',1)[0])})
        print(json.dumps({'seed':seed,'seconds':time.time()-started,'endpoints':{c:histories[c][-1]['sibling']['heldout_symmetric_all_source_mass_iou'] for c in conditions},'budget_checks':checks}),flush=True)
        (args.out_dir/'results.partial.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for c in conditions:
        for a,b in combinations(args.seeds,2):
            result['pairwise'].append({'condition':c,'seeds':[a,b],**compare(saved[(a,c)],saved[(b,c)],20)})
    result['wall_seconds']=time.time()-started
    (args.out_dir/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.out_dir/'results.partial.json').unlink()


if __name__=='__main__':main()
