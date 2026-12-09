"""Exercise the train loader, the inverse delta transform, and the real-dimension loss gradient."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
from train_from_yaml import load_train_config
import train_pytorch as module
from openpi.training import data_loader as dl
from openpi import transforms

for dataset_id in sys.argv[1:]:
    root=Path(__file__).resolve().parent/dataset_id
    cfg,_=load_train_config(root/'train.yaml')
    dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    view=Path(dc.repo_id)
    proof=json.loads((root/'stats_provenance.json').read_text())
    source=dl.create_torch_dataset(dc,10,cfg.model,split='train')
    aug=dl.transform_dataset(source,dc,action_horizon=10)
    assert len(source)==proof['frames']
    names=proof['model_order']
    assert len(dc.norm_stats['actions'].mean)==len(names)==20
    order=proof['model_to_raw']
    meta=json.loads((view/'meta/info.json').read_text())
    for i in [0,len(source)//2,len(source)-1]:
        raw=source[i]
        ep=int(raw['episode_index'])
        frame=int(raw['frame_index'])
        path=view/meta['data_path'].format(episode_index=ep,episode_chunk=ep//meta['chunks_size'])
        tab=pq.read_table(path,columns=['action','observation.state'])
        t=np.arange(3,13)+frame
        s=np.asarray(tab['observation.state'][frame].as_py(),np.float32)[order]
        a=np.array([tab['action'][int(j)].as_py() for j in np.minimum(t,len(tab)-1)],np.float32)[:,order]
        act=a-s
        np.testing.assert_array_equal(np.asarray(raw['action'])[:,order],a)
        np.testing.assert_array_equal(np.asarray(raw['observation.state'])[order],s)
        expected=transforms.Normalize(dc.norm_stats,use_quantiles=True)({'state':s,'actions':act.copy()})
        got=aug[i]
        assert got['actions'].shape==(10,32) and np.isfinite(got['actions']).all()
        np.testing.assert_allclose(got['actions'][:,:20],expected['actions'],rtol=1e-4,atol=2e-4)
        np.testing.assert_array_equal(got['actions'][:,20:],0)
        np.testing.assert_allclose(got['state'][:20],expected['state'],rtol=1e-4,atol=2e-4)
        restored=act.copy(); result=transforms.AbsoluteActions((True,)*20)({'state':s,'actions':restored})
        np.testing.assert_allclose(result['actions'],a,atol=5e-7)
    module._set_action_dim_layout(cfg)
    module._probe_connect(str(view))
    x=torch.ones((1,10,32),requires_grad=True)
    module.reduce_flow_loss(x,'groot').backward()
    assert torch.all(x.grad[:,:,:20]>0) and torch.all(x.grad[:,:,20:]==0)
    print('CONTRACT_OK',dataset_id,len(source),names,'shape',got['actions'].shape,flush=True)
