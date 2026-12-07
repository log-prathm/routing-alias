"""Occupancy-conditioned reference for the complete discovery/scoring sibling statistic."""
import argparse
import ctypes
import hashlib
import json
import subprocess
import time
import tempfile
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from evaluate_crossfit_stability import directed_best_matches
from gsd_historical.model_io import load_model

ROOT=Path(__file__).resolve().parent
_LIB=None


def curveball(ids,sweeps,seed):
    global _LIB
    ids=np.array(ids,dtype=np.int32,order='C',copy=True)
    if ids.ndim!=2 or ids.shape[1]<1 or (np.diff(ids,axis=1)<=0).any():
        raise ValueError('Require sorted, distinct neighbors and a positive fixed row degree')
    if _LIB is None:
        source = ROOT / 'curveball.cpp'
        with tempfile.TemporaryDirectory(prefix='routing-curveball-') as scratch:
            library = Path(scratch) / 'kernel.so'
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC',
                            str(source), '-o', str(library)], check=True)
            _LIB = ctypes.CDLL(str(library))
        _LIB.curveball.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
                                  ctypes.c_int, ctypes.c_uint64]
        _LIB.curveball.restype = ctypes.c_int
    status=_LIB.curveball(ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),len(ids),ids.shape[1],sweeps,seed)
    if status:raise ValueError('Curveball supports row degrees from 1 through 64')
    return ids


def binary(ids,k):
    return sparse.csr_matrix((np.ones(ids.size,dtype=np.float32),ids.ravel(),np.arange(0,ids.size+1,ids.shape[1],dtype=np.int64)),shape=(len(ids),k))


def support(ids,k):return np.bincount(ids.ravel(),minlength=k).astype(np.float64)


def mapping_score(ids,counts,mapping,eligible):
    overlap=np.zeros(len(counts),dtype=np.int64)
    for start in range(0,len(ids),8192):
        a=ids[start:start+8192]
        paired=mapping[a]
        present=(paired[:,:,None]==a[:,None,:]).any(2)&eligible[a]&(paired>=0)
        overlap+=np.bincount(a[present],minlength=len(counts))
    valid=eligible&(mapping>=0)&(counts>0)
    target=np.maximum(mapping,0)
    union=counts+counts[target]-overlap
    iou=np.divide(overlap,union,out=np.zeros_like(counts),where=valid&(union>0))
    numerator=float(iou@counts);total=float(counts.sum());matched=float(counts[valid].sum())
    return {'all_source_iou':numerator/total if total else 0.,
            'conditional_iou':numerator/matched if matched else None,
            'eligible_mass':float(counts[eligible].sum()/total) if total else 0.,
            'n_matched':int(valid.sum())}


def statistic(discovery,score,k,min_support=20,random_seed=0):
    ds=support(discovery,k);ss=support(score,k)
    db=binary(discovery,k);cross=(db.T@db).tocsr()
    mapping,eligible=directed_best_matches({'supports':ds},{'supports':ds},cross,min_support,exclude_self=True)
    actual=mapping_score(score,ss,mapping,eligible)
    discovery_score=mapping_score(discovery,ds,mapping,eligible)
    candidates=np.flatnonzero(eligible);random_mapping=np.full(k,-1,dtype=np.int32)
    rng=np.random.default_rng(random_seed)
    for j in candidates:
        options=candidates[candidates!=j]
        if len(options):random_mapping[j]=rng.choice(options)
    random_score=mapping_score(score,ss,random_mapping,eligible)
    return {'heldout':actual,'discovery':discovery_score,'random_sibling_heldout':random_score,
            'eligible_candidates':len(candidates),'mapping_sha256':hashlib.sha256(mapping.tobytes()).hexdigest()}


@torch.no_grad()
def extract(cp,val,out):
    model,ckpt=load_model(cp,'cpu')
    # Skip local U/V computation only. Historical maha, qform, Top-M and
    # falloff arithmetic remain exactly those used by the saved model.
    model.rank=0
    arrays=[]
    for name,start,stop in [('discovery',120000,200000),('score',200000,300000)]:
        chunks=[]
        for at in range(start,stop,256):
            x=torch.from_numpy(np.array(val[at:min(at+256,stop)],dtype=np.float32))*ckpt['scale']
            enc=model.encode(x)
            if not (enc['w']>0).all():raise ValueError('Variable nonzero degree requires a generalized null kernel')
            chunks.append(np.sort(enc['idx'].numpy().astype(np.int32),axis=1))
        ids=np.concatenate(chunks);np.save(out/f'{name}_routes.npy',ids);arrays.append(ids)
    return arrays,ckpt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition',choices=['all','winner'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--replicates',type=int,default=99)
    p.add_argument('--sweeps',type=int,default=40)
    p.add_argument('--out_dir',type=Path,required=True)
    p.add_argument('--val_path',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--routes',type=Path)
    p.add_argument('--crossfit',type=Path,required=True)
    args=p.parse_args()
    if args.replicates<2 or args.sweeps<1:p.error('Require at least two replicas and one sweep')
    if args.out_dir.exists():raise ValueError('Use a fresh output directory')
    if args.routes is None and (args.val_path is None or args.checkpoint is None):
        p.error('Supply routes or both val_path and checkpoint')
    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True)
    started=time.time()
    if args.routes is not None:
        with np.load(args.routes) as archive:
            d, s = archive['discovery'], archive['score']
        k = 3072
        for name, ids, rows in [('discovery', d, 80000), ('score', s, 100000)]:
            if (ids.shape != (rows, 8) or ids.dtype != np.int32
                    or ids.min() < 0 or ids.max() >= k or (np.diff(ids, axis=1) <= 0).any()):
                raise ValueError(f'Invalid archived routing matrix: {name}')
            np.save(args.out_dir / f'{name}_routes.npy', ids)
        name = (f'gpt2_l6_gsd_controlled_seed{args.seed}.pt' if args.condition == 'all'
                else f'gpt2_l6_gsd_m8_winnerema_step2000_seed{args.seed}.pt')
        provenance = {'route_archive_sha256': hashlib.sha256(args.routes.read_bytes()).hexdigest()}
    else:
        cp = args.checkpoint
        (d, s), ckpt = extract(cp, np.load(args.val_path,mmap_mode='r'), args.out_dir)
        k = ckpt['n_splats']
        name = cp.name
        provenance = {'checkpoint_sha256': hashlib.sha256(cp.read_bytes()).hexdigest()}
    ds,ss=support(d,k),support(s,k)
    observed=statistic(d,s,k)
    historical=json.loads(args.crossfit.read_text())
    original=next(r['nearest_sibling']['heldout_symmetric_all_source_mass_iou'] for r in historical['within'] if Path(r['path']).name==name)
    assert abs(observed['heldout']['all_source_iou']-original)<1e-7,(observed,original)
    result={'configuration':{key:str(v) if isinstance(v,Path) else v for key,v in vars(args).items()},
            'checkpoint':name,**provenance,
            'protocol':'historical_matched_protocol.md','observed':observed,
            'original_repaired_sibling_iou':original,'mixing':[],'replicates':[],
            'scope':'Occupancy-conditioned Monte Carlo reference; finite mixing, token dependence and geometry prevent an exact inferential p-value.'}
    print(json.dumps({'stage':'observed','condition':args.condition,'seed':args.seed,'seconds':time.time()-started,'statistic':observed}),flush=True)
    def randomize(sweeps,seed):
        rd=curveball(d,sweeps,seed);rs=curveball(s,sweeps,seed+1)
        assert np.array_equal(support(rd,k),ds) and np.array_equal(support(rs,k),ss)
        assert (np.diff(rd,axis=1)>0).all() and (np.diff(rs,axis=1)>0).all()
        return rd,rs
    for chain in range(4):
        for sweeps in [0,1,5,10,20,40]:
            rd,rs=randomize(sweeps,1000000+chain*100)
            z=statistic(rd,rs,k,random_seed=chain)
            # Fraction of original edges retained at the same token identities.
            z['discovery_original_edge_retention']=float((rd[:,:,None]==d[:,None,:]).any(2).mean())
            result['mixing'].append({'chain':chain,'sweeps':sweeps,**z})
        print(json.dumps({'stage':'mixing','chain':chain,'seconds':time.time()-started,'last':result['mixing'][-1]}),flush=True)
    for rep in range(args.replicates):
        rd,rs=randomize(args.sweeps,2000000+rep*100)
        result['replicates'].append({'replicate':rep,**statistic(rd,rs,k,random_seed=rep)})
        if rep%10==0:
            print(json.dumps({'stage':'null','replicate':rep,'seconds':time.time()-started,'iou':result['replicates'][-1]['heldout']['all_source_iou']}),flush=True)
            (args.out_dir/'results.partial.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    values=np.array([r['heldout']['all_source_iou'] for r in result['replicates']])
    observed_value=observed['heldout']['all_source_iou'];exceed=int((values>=observed_value).sum())
    result['summary']={'observed':observed_value,'null_mean':float(values.mean()),'null_sd':float(values.std(ddof=1)),
                       'null_min':float(values.min()),'null_max':float(values.max()),'null_quantiles':np.quantile(values,[.025,.5,.975]).tolist(),
                       'excess_over_null_mean':float(observed_value-values.mean()),'exceedances':exceed,
                       'monte_carlo_tail_reference':(1+exceed)/(1+len(values)),
                       'warning':'Tail reference is simulation resolution under an approximate fixed-margin null, not a document-level significance claim.'}
    result['wall_seconds']=time.time()-started
    (args.out_dir/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.out_dir/'results.partial.json').unlink(missing_ok=True)
    print(json.dumps({'stage':'complete',**result['summary'],'seconds':time.time()-started}),flush=True)


if __name__=='__main__':main()
