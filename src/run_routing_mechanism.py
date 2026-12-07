"""Controlled router-only study of the historical fixed-variance algorithm.

U/V and amplitudes do not enter pre-resampling routing dynamics. This study
isolates center learning; it makes no decoder-fidelity or semantic claims.
Real-cache defaults are a reduced-width exploratory pilot, not the historical
3072-component replication. Every condition has identical initial centers and
minibatches for a given seed; random-one draws use a separate torch generator.
"""
import argparse
import hashlib
import json
import platform
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

from routing_controls import select_center_updates
from evaluate_crossfit_stability import nearest_crossfit, hungarian_crossfit
from evaluate_sae_stability import feature_occupancy
from evaluate_within_run_redundancy import collision_graphs


@torch.no_grad()
def encode(x, mu, variance, top_m, tau):
    inv = variance.reciprocal()
    distance = ((x.square() * inv).sum(1, keepdim=True)
                - 2 * x @ (mu * inv).T + (mu.square() * inv).sum(1))
    # Only selected distances enter legacy weights. Keep the historical formula.
    best, idx = distance.topk(min(top_m + 1, len(mu)), largest=False, dim=1)
    w = torch.exp(-best[:, :top_m] / (2 * x.shape[1] * tau))
    return idx[:, :top_m], w, best


@torch.no_grad()
def center_update(x, mu, idx, weights, alpha):
    # Algebraically the same weighted sums as historical index_add_, without
    # materializing [batch, top_m, dimension] repeated token vectors.
    responsibility = x.new_zeros((len(x), len(mu)))
    responsibility.scatter_add_(1, idx, weights)
    mass = responsibility.sum(0)
    numerator = responsibility.T @ x
    touched = mass > 1e-6
    mu[touched] = (1 - alpha) * mu[touched] + alpha * numerator[touched] / mass[touched,None]
    mu.clamp_(-200,200)
    return int(touched.sum()), float(mass.sum())


@torch.no_grad()
def routes(x, mu, variance, top_m, tau, batch_size=512):
    indices=[]; weights=[]; top1_gaps=[]; boundary_gaps=[]; qerror=[]
    for start in range(0,len(x),batch_size):
        idx,w,d=encode(x[start:start+batch_size],mu,variance,top_m,tau)
        indices.append(idx.cpu().numpy());weights.append(w.cpu().numpy())
        top1_gaps.extend(((d[:,1]-d[:,0])/x.shape[1]).cpu().tolist())
        if d.shape[1]>top_m:
            boundary_gaps.extend(((d[:,top_m]-d[:,top_m-1])/x.shape[1]).cpu().tolist())
        qerror.extend((d[:,0]/x.shape[1]).cpu().tolist())
    ids=np.concatenate(indices);w=np.concatenate(weights)
    rows=np.repeat(np.arange(len(x)),top_m)
    codes=sparse.csr_matrix((w.ravel(),(rows,ids.ravel())),shape=(len(x),len(mu)))
    codes.eliminate_zeros()
    binary,supports,occupancy=feature_occupancy(codes)
    return {'binary':binary,'supports':supports,'top1':ids[:,0], 'occupancy':occupancy,
            'mean_nearest_mahalanobis_per_dim':float(np.mean(qerror)),
            'median_top1_gap_per_dim':float(np.median(top1_gaps)),
            'median_topm_boundary_gap_per_dim':float(np.median(boundary_gaps)) if boundary_gaps else None}


def summarize(discovery,score,min_support):
    sibling=nearest_crossfit(discovery,discovery,score,score,min_support,exclude_self=True)
    table=discovery['binary'].T@discovery['binary']
    return {'sibling':sibling,'score_occupancy':score['occupancy'],
            'discovery_collision_graphs':collision_graphs(table,discovery['supports'],discovery['supports']>=min_support,[.8,.95]),
            **{key:score[key] for key in ['mean_nearest_mahalanobis_per_dim','median_top1_gap_per_dim','median_topm_boundary_gap_per_dim']}}


def compare(a,b,min_support):
    return {'score_top1_ari':float(adjusted_rand_score(a[1]['top1'],b[1]['top1'])),
            'score_top1_ami':float(adjusted_mutual_info_score(a[1]['top1'],b[1]['top1'])),
            'nearest':nearest_crossfit(a[0],b[0],a[1],b[1],min_support),
            'hungarian':hungarian_crossfit(a[0],b[0],a[1],b[1],min_support)}


def contraction_control():
    mu=torch.tensor([[-1.,0.],[1.,0.]],dtype=torch.float64)
    x=torch.tensor([[-.5,1.],[.5,-1.]],dtype=torch.float64)
    idx=torch.tensor([[0,1],[0,1]]);w=torch.ones(2,2,dtype=torch.float64)
    trajectory=[]
    for step in range(101):
        observed=float(torch.linalg.vector_norm(mu[0]-mu[1]));expected=2*.9**step
        trajectory.append({'step':step,'distance':observed,'predicted':expected})
        if step<100: center_update(x,mu,idx,w,.1)
    error=max(abs(r['distance']-r['predicted']) for r in trajectory)
    assert error<1e-12
    return {'assumption':'exactly shared weighted minibatch target', 'max_abs_error':error,'trajectory':trajectory}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train_path',type=Path)
    p.add_argument('--val_path',type=Path)
    p.add_argument('--discovery_path',type=Path,
                   help='Optional distinct source split; use together with score_path')
    p.add_argument('--score_path',type=Path)
    p.add_argument('--source_manifest',type=Path)
    p.add_argument('--synthetic',action='store_true')
    p.add_argument('--pool_rows',type=int,default=65536)
    p.add_argument('--eval_rows',type=int,default=8192)
    p.add_argument('--n_splats',type=int,default=256)
    p.add_argument('--top_m',type=int,nargs='+',default=[8])
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--snapshots',type=int,nargs='+',default=[0,100,250,500,1000])
    p.add_argument('--batch_size',type=int,default=512)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--conditions',nargs='+',default=['all','winner','random_one','all_rate'])
    p.add_argument('--pool_seed',type=int,default=20260907)
    p.add_argument('--data_seed',type=int,default=0)
    p.add_argument('--control_seed',type=int,default=100000)
    p.add_argument('--scale',type=float,default=.13160744819701173)
    p.add_argument('--tau',type=float,default=.1)
    p.add_argument('--alpha',type=float,default=.1)
    p.add_argument('--min_support',type=int,default=20)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--out_dir',type=Path,required=True)
    args=p.parse_args()
    if args.out_dir.exists(): raise ValueError('Use a new output directory to preserve prior results')
    if args.steps<1 or args.eval_rows<1 or args.batch_size<1: raise ValueError('Positive sizes required')
    torch.set_num_threads(args.threads)
    rng=np.random.default_rng(args.pool_seed)
    if args.synthetic:
        truth=rng.normal(size=(16,16)).astype(np.float32)*3
        def draw(n): return truth[rng.integers(len(truth),size=n)]+rng.normal(size=(n,16)).astype(np.float32)*.6
        pool=draw(args.pool_rows);match=draw(args.eval_rows);score=draw(args.eval_rows)
        provenance={'synthetic':'16 isotropic Gaussian clusters in 16 dimensions','ground_truth_centers':truth.tolist()}
    else:
        if args.train_path is None:p.error('Real data require train_path')
        separate=args.discovery_path is not None or args.score_path is not None
        if separate:
            if args.discovery_path is None or args.score_path is None:p.error('Supply both discovery_path and score_path')
            paths=[args.train_path.resolve(),args.discovery_path.resolve(),args.score_path.resolve()]
            if len(set(paths))!=3:p.error('Source-split files must be distinct')
            match_array=np.load(args.discovery_path,mmap_mode='r')
            score_array=np.load(args.score_path,mmap_mode='r')
            if min(len(match_array),len(score_array))<args.eval_rows:p.error('Insufficient evaluation rows')
            match_start=score_start=0
        else:
            if args.val_path is None:p.error('Supply val_path or distinct discovery/score paths')
            val=np.load(args.val_path,mmap_mode='r')
            if args.eval_rows>80000 or 200000+args.eval_rows>len(val):p.error('Evaluation slices exceed permitted boundaries')
            match_array=score_array=val
            match_start,score_start=120000,200000
        mmap=np.load(args.train_path,mmap_mode='r')
        pool_ids=np.sort(rng.choice(len(mmap),size=min(args.pool_rows,len(mmap)),replace=False))
        pool=np.array(mmap[pool_ids],dtype=np.float32)*args.scale
        match=np.array(match_array[match_start:match_start+args.eval_rows],dtype=np.float32)*args.scale
        score=np.array(score_array[score_start:score_start+args.eval_rows],dtype=np.float32)*args.scale
        provenance={'train_shape':list(mmap.shape),'pool_row_indices_sha256':hashlib.sha256(pool_ids.tobytes()).hexdigest(),
                    'match_slice':[match_start,match_start+args.eval_rows],
                    'score_slice':[score_start,score_start+args.eval_rows],
                    'dataset_identity':'see source manifest' if args.source_manifest else 'unverified historical cache',
                    'input_pool_sha256':hashlib.sha256(pool.tobytes()).hexdigest()}
        if args.source_manifest:
            provenance['source_manifest']=str(args.source_manifest)
            provenance['source_manifest_sha256']=hashlib.sha256(args.source_manifest.read_bytes()).hexdigest()
            source_record=json.loads(args.source_manifest.read_text())
            for path in [args.train_path,args.discovery_path,args.score_path] if separate else [args.train_path,args.val_path]:
                expected=source_record.get('sha256',{}).get(path.name)
                if expected is None:raise ValueError(f'Source manifest has no hash for {path.name}')
                digest=hashlib.sha256()
                with path.open('rb') as source_file:
                    for block in iter(lambda:source_file.read(1024*1024),b''):digest.update(block)
                if digest.hexdigest()!=expected:raise ValueError(f'Source hash mismatch: {path}')
            provenance['source_array_hashes_verified']=True
    if not 1<=min(args.top_m)<=max(args.top_m)<args.n_splats<=len(pool):p.error('Require 1 <= M < K <= pool size')
    args.out_dir.mkdir(parents=True)
    if not args.synthetic:np.save(args.out_dir/'pool_indices.npy',pool_ids)
    pool=torch.from_numpy(pool).to(args.device);match=torch.from_numpy(match).to(args.device);score=torch.from_numpy(score).to(args.device)
    variance=pool.var(0).clamp_min(1e-6)
    snapshots=sorted({s for s in args.snapshots if 0<=s<=args.steps}|{args.steps})
    summary={'schema_version':1,'status':'exploratory router-only experiment; no decoder or semantic evaluation',
             'configuration':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             'environment':{'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version()},
             'provenance':provenance,'contraction_control':contraction_control(),'runs':[],'pairwise':[]}
    started=time.time()
    saved={}
    for m in args.top_m:
        for seed in args.seeds:
            initial_ids=np.random.default_rng(seed).choice(len(pool),args.n_splats,replace=False)
            initial_mu=pool[torch.tensor(initial_ids,device=args.device)].clone()
            for condition in args.conditions:
                mu=initial_mu.clone();data_rng=np.random.default_rng(args.data_seed)
                control_rng=torch.Generator(device=args.device).manual_seed(args.control_seed)
                records=[]; touched_total=0;mass_total=0.
                for step in range(args.steps+1):
                    if step in snapshots:
                        d=routes(match,mu,variance,m,args.tau);s=routes(score,mu,variance,m,args.tau)
                        record={'optimizer_updates':step, 'cumulative_center_update_events':touched_total,
                                'cumulative_assigned_weight':mass_total, **summarize(d,s,args.min_support)}
                        records.append(record);saved[(m,seed,condition,step)]=(d,s)
                        torch.save({'mu':mu.cpu(),'variance':variance.cpu(),'seed':seed,'condition':condition,'top_m':m,'optimizer_updates':step},args.out_dir/f'm{m}_{condition}_seed{seed}_step{step}.pt')
                    if step==args.steps:break
                    rows=torch.from_numpy(data_rng.integers(len(pool),size=args.batch_size)).to(args.device)
                    x=pool[rows];idx,w,_=encode(x,mu,variance,m,args.tau)
                    idx,w,mult=select_center_updates(idx,w,condition,control_rng)
                    touched,mass=center_update(x,mu,idx,w,args.alpha*mult)
                    touched_total+=touched;mass_total+=mass
                summary['runs'].append({'top_m':m,'seed':seed,'condition':condition,'trajectory':records})
                print(json.dumps({'top_m':m,'seed':seed,'condition':condition,'seconds':round(time.time()-started,1),
                                  'sibling_iou':records[-1]['sibling']['heldout_symmetric_all_source_mass_iou'],
                                  'severe_fraction':records[-1]['discovery_collision_graphs']['0.95']['eligible_feature_fraction_involved']}),flush=True)
                (args.out_dir/'results.partial.json').write_text(json.dumps(summary,indent=2)+'\n')
        for condition in args.conditions:
            for step in snapshots:
                for a,b in combinations(args.seeds,2):
                    summary['pairwise'].append({'top_m':m,'condition':condition,'step':step,'seeds':[a,b],
                        **compare(saved[(m,a,condition,step)],saved[(m,b,condition,step)],args.min_support)})
        # Release sparse route buffers after finishing this routing budget.
        saved.clear()
    summary['wall_seconds']=time.time()-started
    (args.out_dir/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (args.out_dir/'results.partial.json').unlink()
    print('COMPLETE',args.out_dir,flush=True)

if __name__=='__main__':main()
