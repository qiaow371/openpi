import sys, json, dataclasses
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
from train_from_yaml import load_train_config
from openpi.training import data_loader as dl
from openpi import transforms as tf
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from train_pytorch import reduce_flow_loss
config,_=load_train_config(Path('configs/train_rm03_117_120.yaml')); dc=config.data.create(config.assets_dirs,config.model)
assert config.model.action_horizon==10 and dc.action_delay_sec==.2
assert config.model.action_dim==32 and config.flow_loss=='groot'
assert config.data.interleave_grippers and list(config.data.delta_action_dims)==[7,-1,7,-1]
assert not config.data.adapt_to_pi
root=Path(dc.repo_id); order=list(range(7))+[14]+list(range(7,14))+[15]; mask=np.array([1]*7+[0]+[1]*7+[0],bool); reports=[]
def check_times(ts,idx,query):
 np.testing.assert_allclose(ts[query]-ts[idx],.2+np.arange(10)/15,rtol=0,atol=2e-5)
# Exercise the real LeRobot index sampler against independent synthetic episodes.
class Fixture: pass
f=Fixture(); f.episode_data_index={'from':torch.tensor([0,30]),'to':torch.tensor([30,60])}; f.delta_indices={'action':list(range(3,13))}
for ep,idx in [(0,0),(0,10),(0,17),(0,18),(1,30),(1,47),(1,59)]:
 q,p=LeRobotDataset._get_query_indices(f,idx,ep); valid=not bool(p['action_is_pad'].any())
 assert valid==(idx-ep*30<=17)
 assert all(ep*30<=int(v)<(ep+1)*30 for v in q['action'])
 if valid: check_times(np.arange(60)/15,idx,q['action'])
for bad in [0,-3,6,2]:
 try:check_times(np.arange(60)/15,10,np.arange(10+bad,20+bad))
 except AssertionError:pass
 else:raise AssertionError('Bad offset passed')
# Channel pad is excluded by the actual train/valid reducer.
x=torch.rand(2,10,32,requires_grad=True); loss=reduce_flow_loss(x,'groot'); changed=x.detach().clone();changed[...,16:]=10000
assert torch.allclose(loss.detach(),reduce_flow_loss(changed,'groot'))
loss.backward(); assert not x.grad[...,16:].any() and torch.allclose(x.grad[...,:16],torch.full_like(x.grad[...,:16],1/320))
for split in ['train','val']:
 ds=dl.create_torch_dataset(dc,10,config.model,split=split)
 sub=ds
 while not isinstance(sub,dl.IndexedSubset):sub=sub._dataset
 raw=sub._dataset; ids=sub._indices
 eps=dl._episode_index_list(raw); frames=list(raw.hf_dataset['frame_index']); lengths=dl._load_episode_lengths(dc.repo_id)
 assert all(int(frames[i])+12<lengths[eps[i]] for i in ids)
 # Sample head/middle/last legal anchor in three actual episodes in each split.
 for ep in sorted(set(eps[i] for i in ids))[:3]:
  choices=[i for i in ids if eps[i]==ep]
  table=pq.read_table(root/f'data/chunk-000/episode_{ep:06d}.parquet');ts=np.array(table['timestamp'].to_pylist());a=np.array(table['action'].to_pylist());s=np.array(table['observation.state'].to_pylist())
  for idx in [choices[0],choices[len(choices)//2],choices[-1]]:
   fr=int(frames[idx]); query,padding=raw._get_query_indices(idx,ep); assert not padding['action_is_pad'].any()
   local=np.array(query['action'])-int(raw.episode_data_index['from'][ep]); check_times(ts,fr,local)
   captured={}; orig=raw._query_videos
   def capture(q,e): captured.update(q);return orig(q,e)
   raw._query_videos=capture
   try:item=ds[ids.index(idx)]
   finally:raw._query_videos=orig
   np.testing.assert_allclose(np.asarray(item['action']),a[local]);np.testing.assert_allclose(np.asarray(item['observation.state']),s[fr])
   assert set(captured)==set(raw.meta.video_keys)
   for k,v in captured.items():np.testing.assert_allclose(v,[ts[fr]],rtol=0,atol=2e-5)
   # Verify decoded camera data are present and come from the current observation query.
   assert all(np.asarray(item[k]).size>0 for k in raw.meta.video_keys)
   rep=tf.compose(dc.repack_transforms.inputs)(dict(item)); pre=tf.compose(dc.data_transforms.inputs)(rep)
   expected=a[local][:,order].copy();expected[:,mask]-=s[fr,order][mask]
   np.testing.assert_allclose(pre['actions'],expected,atol=2e-6);np.testing.assert_allclose(pre['state'],s[fr,order],atol=2e-6)
   full=dl.transform_dataset(ds,dc,action_horizon=10)[ids.index(idx)]
   assert full['actions'].shape==(10,32) and full['state'].shape==(32,)
   assert np.all(full['actions'][:,16:]==0)
   batch=dl._collate_fn([full,full]); assert batch['actions'].shape==(2,10,32)
   reports.append({'split':split,'episode':ep,'frame':fr,'image_timestamp':float(ts[fr]),'action0_timestamp':float(ts[local[0]]),'delay':float(ts[local[0]]-ts[fr]),'last_action_timestamp':float(ts[local[-1]]),'shape':[2,10,32],'cameras':list(captured)})
 if split=='train':assert len(ds)==152959
print('PIPELINE_VERIFIED',json.dumps({'samples':reports,'synthetic_sampler':'passed including boundaries','negative_offsets':'rejected 0,-3,6,2','loss_pad_mask':'passed; real16 only','mapping':'raw L7 R7 LG RG -> L7 LG R7 RG; joint deltas at obs t, absolute grippers; 16 valid + 16 pad','checkpoint':config.pytorch_weight_path}),flush=True)
Path('rm03_setup/pipeline_verification.json').write_text(json.dumps(reports,indent=2))
