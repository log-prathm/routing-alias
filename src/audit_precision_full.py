"""Full historical score-slice routing precision sensitivity; no training."""
import argparse
import json
import time
from pathlib import Path
from itertools import combinations
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score
from gsd_historical.model_io import load_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-path', type=Path, required=True)
    parser.add_argument('--checkpoints-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4);started=time.time()
    raw=np.load(args.val_path,mmap_mode='r')
    result={'slice':[200000,300000],'batch_size':256,'threads':4,'precision':'float32 versus float64 recomputation from identical saved float32 parameters and scaled float32 inputs','runs':[],'pairwise':[]}
    saved={}
    with torch.no_grad():
        for condition in ['all','winner']:
            for seed in range(3):
                name=f'gpt2_l6_gsd_controlled_seed{seed}.pt' if condition=='all' else f'gpt2_l6_gsd_m8_winnerema_step2000_seed{seed}.pt'
                model,ckpt=load_model(args.checkpoints_dir/name,'cpu');model.rank=0
                x=torch.from_numpy(np.array(raw[200000:300000],dtype=np.float32))*ckpt['scale']
                ids={};ties={}
                for label in ['float32','float64']:
                    if label=='float64':model.double()
                    chunks=[];t=[]
                    for start in range(0,len(x),256):
                        batch=x[start:start+256]
                        if label=='float64':batch=batch.double()
                        neg,idx=(-model.maha_all(batch)/768).topk(8,dim=-1)
                        chunks.append(idx.numpy());t.extend((neg[:,0]==neg[:,1]).tolist())
                    ids[label]=np.concatenate(chunks);ties[label]=float(np.mean(t))
                    saved[(condition,seed,label)]=ids[label][:,0]
                    np.save(args.out/f'top1_{condition}_seed{seed}_{label}.npy',ids[label][:,0])
                z={'condition':condition,'seed':seed,'exact_top1_tie_fraction':ties,
                    'top1_disagreement':float(np.mean(ids['float32'][:,0]!=ids['float64'][:,0])),
                    'topm_set_disagreement':float(np.mean((np.sort(ids['float32'],axis=1)!=np.sort(ids['float64'],axis=1)).any(1)))}
                result['runs'].append(z);print(json.dumps(z),flush=True)
    for condition in ['all','winner']:
        for a,b in combinations(range(3),2):
            result['pairwise'].append({'condition':condition,'seeds':[a,b],**{label:float(adjusted_rand_score(saved[(condition,a,label)],saved[(condition,b,label)])) for label in ['float32','float64']}})
    result['wall_seconds']=time.time()-started
    (args.out/'precision_full_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['pairwise']),flush=True)

if __name__=='__main__':main()
