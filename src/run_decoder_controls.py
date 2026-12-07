"""Reduced-width full-decoder controls with measured QR maintenance effects.

Uses the identical fixed training pool and center initializations as the
router-only pilot. All rules retain Top-M reconstruction. The learning-rate
schedule and evaluation budget are explicit. No resampling or covariance fit.
"""
import argparse
import json
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import torch

from gsd_historical.splat import GaussianSplatDict
from routing_controls import select_center_updates
from run_routing_mechanism import center_update, routes, summarize, compare


@torch.no_grad()
def qr_audit(model, x):
    """Apply legacy QR, measure its jump and the function-preserving alternative.

    The actual training path remains legacy QR. The compensated decoder is
    restored immediately, so the counterfactual has no optimizer-state effect.
    """
    before=model(x)[0]
    q,r=torch.linalg.qr(model.U,mode='reduced')
    old_v=model.V.detach().clone()
    model.U.copy_(q)
    after=model(x)[0]
    model.V.copy_(old_v@r.transpose(-1,-2))
    compensated=model(x)[0]
    model.V.copy_(old_v)
    norm=x.double().square().sum().item()
    return {'legacy_reconstruction_jump_nmse':float((after-before).double().square().sum()/norm),
            'compensated_reconstruction_jump_nmse':float((compensated-before).double().square().sum()/norm),
            'before_nmse':float((before-x).double().square().sum()/norm),
            'after_nmse':float((after-x).double().square().sum()/norm),
            'negative_R_diagonal_fraction':float((r.diagonal(dim1=-2,dim2=-1)<0).float().mean())}


@torch.no_grad()
def reconstruction_metrics(model,x,batch_size=128):
    error=norm=0.
    for start in range(0,len(x),batch_size):
        b=x[start:start+batch_size];r=model(b)[0]
        error+=(r-b).double().square().sum().item();norm+=b.double().square().sum().item()
    centered=norm-x.double().sum(0).square().sum().item()/len(x)
    return {'nmse':error/norm,'centered_fvu':error/centered}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train_path',type=Path,required=True)
    p.add_argument('--val_path',type=Path,required=True)
    p.add_argument('--pool_indices',type=Path,required=True)
    p.add_argument('--out_dir',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--conditions',nargs='+',default=['all','winner','random_one','all_rate'])
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--snapshots',type=int,nargs='+',default=[0,250,500,1000])
    p.add_argument('--batch_size',type=int,default=512)
    p.add_argument('--eval_rows',type=int,default=8192)
    p.add_argument('--n_splats',type=int,default=256)
    p.add_argument('--rank',type=int,default=4)
    p.add_argument('--top_m',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--warmup_steps',type=int,default=100)
    p.add_argument('--qr_every',type=int,default=100)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cpu')
    p.add_argument('--scale',type=float,default=.13160744819701173)
    args=p.parse_args()
    if args.out_dir.exists():raise ValueError('Use a new output directory')
    if args.eval_rows>80000 or args.steps<1 or args.rank<1:raise ValueError('Invalid experiment dimensions')
    torch.set_num_threads(args.threads)
    indices=np.load(args.pool_indices)
    train=np.load(args.train_path,mmap_mode='r');val=np.load(args.val_path,mmap_mode='r')
    pool=torch.from_numpy(np.array(train[indices],dtype=np.float32)).to(args.device)*args.scale
    discovery=torch.from_numpy(np.array(val[120000:120000+args.eval_rows],dtype=np.float32)).to(args.device)*args.scale
    score=torch.from_numpy(np.array(val[200000:200000+args.eval_rows],dtype=np.float32)).to(args.device)*args.scale
    if len(discovery)!=args.eval_rows or len(score)!=args.eval_rows:raise ValueError('Insufficient validation rows')
    variance=pool.var(0).clamp_min(1e-6)
    args.out_dir.mkdir(parents=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    result={'schema_version':1,'status':'exploratory full-decoder control at reduced dictionary width',
            'configuration':config,'runs':[],'pairwise':[],
            'evaluation_protocol':'fixed steps only; no selection on validation; previously explored cache',
            'qr_policy':'legacy QR with diagnostic function-preserving counterfactual',
            'source_provenance':'historical cache identity and document independence unverified'}
    started=time.time();saved={}
    snapshots=sorted({s for s in args.snapshots if 0<=s<=args.steps}|{args.steps})
    for seed in args.seeds:
        initial_ids=np.random.default_rng(seed).choice(len(pool),args.n_splats,replace=False)
        for condition in args.conditions:
            torch.manual_seed(seed)
            model=GaussianSplatDict(pool.shape[1],args.n_splats,rank=args.rank,top_m=args.top_m,tau=.1).to(args.device)
            with torch.no_grad():
                model.mu.copy_(pool[torch.tensor(initial_ids,device=args.device)])
                model.lv.copy_(variance.log().expand_as(model.lv))
                model.U.copy_(torch.linalg.qr(torch.randn_like(model.U),mode='reduced').Q)
                model.V.zero_()
            model.mu.requires_grad_(False);model.lv.requires_grad_(False)
            trainable=[p for p in model.parameters() if p.requires_grad]
            optimizer=torch.optim.Adam(trainable,lr=args.lr)
            data_rng=np.random.default_rng(0)
            control_rng=torch.Generator(device=args.device).manual_seed(100000)
            trajectory=[];maintenance=[]
            for step in range(args.steps+1):
                if step in snapshots:
                    d=routes(discovery,model.mu,variance,args.top_m,.1)
                    s=routes(score,model.mu,variance,args.top_m,.1)
                    rec={'optimizer_updates':step,'reconstruction':reconstruction_metrics(model,score),**summarize(d,s,20)}
                    trajectory.append(rec);saved[(seed,condition,step)]=(d,s)
                    torch.save({'model_type':'gsd','state_dict':model.state_dict(),'d_model':pool.shape[1],
                        'n_splats':args.n_splats,'rank':args.rank,'top_m':args.top_m,'tau':.1,'scale':args.scale,
                        'init_seed':seed,'center_update':condition,'optimizer_updates':step,'best_step':None,
                        'checkpoint_selection':'fixed_optimizer_updates','configuration':config},args.out_dir/f'{condition}_seed{seed}_updates{step}.pt')
                if step==args.steps:break
                x=pool[torch.from_numpy(data_rng.integers(len(pool),size=args.batch_size)).to(args.device)]
                if step<args.warmup_steps:lr=args.lr*(step+1)/args.warmup_steps
                else:lr=args.lr*.5*(1+np.cos(np.pi*(step-args.warmup_steps)/max(1,args.steps-args.warmup_steps)))
                for group in optimizer.param_groups:group['lr']=lr
                y,enc=model(x);loss=(y-x).square().sum(-1).mean()
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable,1.0)
                with torch.no_grad():
                    model.U.grad.sub_((model.U.grad*model.U).sum(1,keepdim=True)*model.U)
                optimizer.step()
                idx,w,mult=select_center_updates(enc['idx'],enc['w'],condition,control_rng)
                center_update(x,model.mu,idx,w,.1*mult)
                if (step+1)%args.qr_every==0:
                    maintenance.append({'optimizer_updates':step+1,**qr_audit(model,x[:32])})
            result['runs'].append({'seed':seed,'condition':condition,'trajectory':trajectory,'qr_audit':maintenance})
            print(json.dumps({'seed':seed,'condition':condition,'seconds':round(time.time()-started,1),
                              'nmse':trajectory[-1]['reconstruction']['nmse'],
                              'sibling':trajectory[-1]['sibling']['heldout_symmetric_all_source_mass_iou']}),flush=True)
            (args.out_dir/'results.partial.json').write_text(json.dumps(result,indent=2)+'\n')
    for condition in args.conditions:
        for step in snapshots:
            for a,b in combinations(args.seeds,2):
                result['pairwise'].append({'condition':condition,'step':step,'seeds':[a,b],**compare(saved[(a,condition,step)],saved[(b,condition,step)],20)})
    result['wall_seconds']=time.time()-started
    (args.out_dir/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.out_dir/'results.partial.json').unlink()
    print('COMPLETE',args.out_dir,flush=True)

if __name__=='__main__':main()
