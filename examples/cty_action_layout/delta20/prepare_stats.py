"""Fit the three independent 20-D delta policies on their training episodes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import subprocess
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / 'datasets'
ORDER = [*range(7), 14, *range(7,14), 15, 16, 17, 18, 19]
VIEWS = ['observation.images.front', 'observation.images.left', 'observation.images.right']

def video_ok(path, frames):
    if not path.is_file():
        return False
    r = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(path)],capture_output=True,text=True)
    return r.returncode == 0 and r.stdout.strip()==str(frames)

def prepare(ident):
    ds,=DATA.glob(ident+'_*')
    out=ROOT/ident
    out.mkdir(exist_ok=True)
    meta=json.loads((ds/'meta/info.json').read_text())
    rows=[json.loads(line) for line in (ds/'meta/episodes.jsonl').read_text().splitlines()]
    names=meta['features']['action']['names']
    assert meta['fps']==15 and len(names)==20 and names==meta['features']['observation.state']['names']
    assert names[14:]==['gripper','right_gripper','left_shoulder','right_shoulder','waist_pitch','waist_yaw']
    lengths={e['episode_index']:e['length'] for e in rows}
    def check(i):
        kwargs=dict(episode_index=i,episode_chunk=i//meta['chunks_size'])
        return all(video_ok(ds/meta['video_path'].format(video_key=key,**kwargs),lengths[i]) for key in VIEWS)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        complete=[i for i,ok in zip(lengths,pool.map(check,lengths)) if ok]
    assert set(complete)==set(range({'00136':109,'00137':145,'00138':114}[ident])), (ident,complete)
    ids=sorted(complete)
    random.Random(42).shuffle(ids)
    nval=round(len(ids)*0.1)
    val=sorted(ids[:nval]); train=sorted(ids[nval:])
    split=dict(seed=42,val_ratio=0.1,val_episodes=val,train_episodes=train)
    (out/'episode_split.json').write_text(json.dumps(split,indent=2)+'\n')
    states=[]; actions=[]; tail=0; raw_records={}
    for i in train:
        p=ds/meta['data_path'].format(episode_index=i,episode_chunk=i//meta['chunks_size'])
        d=pq.read_table(p,columns=['action','observation.state','timestamp','frame_index','episode_index'])
        n=lengths[i]
        assert len(d)==n and np.all(d['episode_index'].to_numpy()==i)
        np.testing.assert_array_equal(d['frame_index'].to_numpy(),np.arange(n))
        np.testing.assert_allclose(d['timestamp'].to_numpy(),np.arange(n)/15,atol=1e-5)
        s=np.asarray(d['observation.state'].to_pylist(),dtype=np.float32)[:,ORDER]
        a=np.asarray(d['action'].to_pylist(),dtype=np.float32)[:,ORDER]
        offsets=np.arange(n)[:,None]+3+np.arange(10)
        tail+=int((offsets>=n).sum())
        delta=a[np.minimum(offsets,n-1)]-s[:,None,:]
        states.append(s);actions.append(delta[offsets < n])
        raw_records[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    stats={}
    for k,arrays in [('state',states),('actions',actions)]:
        x=np.concatenate(arrays).astype(np.float64)
        assert np.isfinite(x).all()
        stats[k]={field:values.tolist() for field,values in zip(('mean','std','q01','q99'),(x.mean(0),x.std(0),*np.quantile(x,[.01,.99],axis=0)))}
    norm=out/'norm_stats.json'
    norm.write_text(json.dumps({'norm_stats':stats},indent=2)+'\n')
    provenance=dict(dataset=ds.name,frames=sum(map(len,states)),train_episodes=len(train),val_episodes=len(val),excluded=sorted(set(lengths)-set(complete)),camera_keys=VIEWS,model_order=[names[i] for i in ORDER],model_to_raw=ORDER,delta_action_dims=[20],reference='state at observation t, subtract once for all 20 dimensions',fps=15,delay_sec=0.2,horizon=10,tail='loader clips future rows at episode end; exclude zero-weight temporal padding from action statistics',valid_action_steps=sum(map(len,actions)),clipped_action_steps=tail,parquet_sha256=raw_records,norm_sha256=hashlib.sha256(norm.read_bytes()).hexdigest(),split_sha256=hashlib.sha256((out/'episode_split.json').read_bytes()).hexdigest())
    (out/'stats_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(ident,'train',len(train),'held out',len(val),'anchors',provenance['frames'],'norm_sha256',provenance['norm_sha256'],flush=True)
for ident in ['00136','00137','00138']:
    prepare(ident)
