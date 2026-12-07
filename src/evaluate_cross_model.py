"""Prespecified tie-average endpoint evaluation and fixed-margin references."""
import argparse,ctypes,hashlib,json,time
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from scipy import sparse
from run_routing_mechanism import routes
import evaluate_sibling_null as legacy_null


def tie_stat(discovery,score,min_support=20):
    ds=np.asarray(discovery.sum(0)).ravel().astype(np.float64);ss=np.asarray(score.sum(0)).ravel().astype(np.float64)
    dc=(discovery.T@discovery).toarray().astype(np.float64);sc=(score.T@score).toarray().astype(np.float64)
    eligible=np.flatnonzero(ds>=min_support);values=np.zeros((len(ds),3));tied_count=0
    for i in eligible:
        c=eligible[(eligible!=i)&(dc[i,eligible]>0)]
        if not len(c):continue
        overlap=dc[i,c];union=ds[i]+ds[c]-overlap;best=np.argmax(overlap/union)
        tied=c[overlap*union[best]==overlap[best]*union]
        denom=ss[i]+ss[tied]-sc[i,tied]
        z=np.divide(sc[i,tied],denom,out=np.zeros(len(tied)),where=denom>0)
        values[i]=[z.min(),z.mean(),z.max()];tied_count+=int(len(tied)>1)
    mass=float(ss.sum());result=ss@values/max(mass,1)
    return {'lower':float(result[0]),'tie_average':float(result[1]),'upper':float(result[2]),
            'eligible_mass':float(ss[eligible].sum()/max(mass,1)),'tied_features':tied_count,
            'score_mean_degree':mass/score.shape[0]}


def shuffled(matrix,sweeps,seed):
    # Compile/load the same source, retaining the historical fixed-degree API.
    legacy_null.curveball(np.array([[0],[1]],dtype=np.int32),0,0)
    fn=legacy_null._LIB.curveball_ragged
    fn.argtypes=[ctypes.POINTER(ctypes.c_int32),ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int,ctypes.c_uint64];fn.restype=ctypes.c_int
    b=matrix.tocsr(copy=True);b.sort_indices();ids=np.array(b.indices,dtype=np.int32);ptr=np.array(b.indptr,dtype=np.int64)
    code=fn(ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),b.shape[0],sweeps,seed)
    if code:raise ValueError('Invalid Curveball input')
    out=sparse.csr_matrix((np.ones(len(ids),dtype=np.float32),ids,ptr),shape=b.shape)
    assert np.array_equal(np.asarray(out.sum(0)),np.asarray(matrix.sum(0)))
    assert np.array_equal(np.diff(out.indptr),np.diff(matrix.indptr))
    assert out.has_canonical_format  # strictly sorted unique neighbors per row
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['gpt2','qwen'],required=True);p.add_argument('--layer',type=int,required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    a=p.parse_args();torch.set_num_threads(2)
    directory=a.run_dir
    protocol=Path(__file__).resolve().parents[1]/'data/inputs/cross_model_protocol.md'
    dest=directory/'evaluated.json'
    if dest.exists():raise ValueError('Evaluation already exists')
    study=json.loads((directory/'results.json').read_text());cache=a.cache_dir;manifest=json.loads((cache/'manifest.json').read_text());scale=manifest['training_scale'][str(a.layer)]
    expected_manifest = study['source_manifest_sha256']
    if hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest() != expected_manifest:
        raise ValueError('Evaluation cache manifest differs from training')
    x = []
    for split in ['validation', 'test']:
        path = cache / f'{split}_layer{a.layer}.npy'
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != manifest['sha256'][path.name]:
                raise ValueError(f'Activation checksum failed: {path}')
        x.append(torch.from_numpy(np.load(path)) * scale)
    result={'model':a.model,'layer':a.layer,'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
            'study_sha256':hashlib.sha256((directory/'results.json').read_bytes()).hexdigest(),'runs':[],'null':[]}
    started=time.time()
    for r in study['runs']:
        cp=torch.load(directory/f'{r["condition"]}_seed{r["seed"]}_step1000.pt',map_location='cpu',weights_only=True)
        d,s=[routes(z,cp['mu'],cp['variance'],8,.1)['binary'] for z in x]
        observed=tie_stat(d,s)
        legacy=r['trajectory'][-1]['sibling']['heldout_symmetric_all_source_mass_iou']
        assert observed['lower']-1e-7<=legacy<=observed['upper']+1e-7
        result['runs'].append({'seed':r['seed'],'condition':r['condition'],**observed,'legacy_first_maximum':legacy})
        if r['condition'] in ['natural_all','natural_winner']:
            records=[];mixing=[]
            def null(sweeps,seed):return tie_stat(shuffled(d,sweeps,seed),shuffled(s,sweeps,seed+1))['tie_average']
            for chain in range(4):
                for sweeps in ([0,1,5,10,20,40] if chain==0 else [20,40]):mixing.append({'chain':chain,'sweeps':sweeps,'iou':null(sweeps,1000000+chain*100)})
            for rep in range(99):records.append(null(40,2000000+rep*100))
            result['null'].append({'seed':r['seed'],'condition':r['condition'],'observed':observed['tie_average'],
                      'values':records,'mean':mean(records),'quantiles':np.quantile(records,[.025,.5,.975]).tolist(),
                      'exceedances':int(np.sum(np.array(records)>=observed['tie_average'])),'mixing':mixing})
        print(json.dumps({'model':a.model,'layer':a.layer,'seed':r['seed'],'condition':r['condition'],'iou':observed['tie_average'],'seconds':time.time()-started}),flush=True)
        (directory/'evaluation.partial.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    result['wall_seconds']=time.time()-started
    partial = directory / 'evaluation.partial.json'
    partial.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    partial.replace(dest)

if __name__=='__main__':main()
