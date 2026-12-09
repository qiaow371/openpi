"""Prepare the local CTY18 run directory inside openpi_train without starting a trainer."""
from pathlib import Path
import json
import shutil
import sys
import yaml

root=Path(__file__).resolve().parent
previous=Path('/workspace/openpi/cty18_curation_00135_20261205')
for file in ['train_pytorch.py','train_from_yaml.py','rank.sh','robot_monitor.json','env.sh']:
    src=(previous/file).read_text()
    if file=='train_pytorch.py':
        old='real = mat[:, :16]'
        assert src.count(old)==1
        src=src.replace(old,'n_real = _probe_n_real(int(mat.shape[1]))\n        real = mat[:, :n_real]').replace('if mat.shape[1] > 16:', 'if mat.shape[1] > n_real:').replace('mat[:, 16:].mean()', 'mat[:, n_real:].mean()')
    if file in ['env.sh','rank.sh']:
        src=src.replace(str(previous),str(root)).replace('export PI05_ACTION_REAL_DIM=16','export PI05_ACTION_REAL_DIM=20').replace('/workspace/openpi/datasets/curation_00135',str(root/'views'))
    if file=='robot_monitor.json':
        d=json.loads(src)
        d.update(units=d['units'][:16]+['rad']*4,action_semantics='all 20 real action dimensions relative to the observation-frame state; grippers are opening ratio deltas')
        src=json.dumps(d,indent=2)+'\n'
    (root/file).write_text(src)
    if file.endswith('.sh'): (root/file).chmod(0o755)
base=yaml.safe_load((previous/'runs/cty18_00135_post_11_deminf_fit00135_ksg_keep36of73_v1.yaml').read_text())
for ident in ['00136','00137','00138']:
    work=root/ident
    proof=json.loads((work/'stats_provenance.json').read_text())
    ds=Path('/workspace/openpi/datasets')/proof['dataset']
    view=root/'views3'/ident
    (view/'meta').mkdir(parents=True,exist_ok=True)
    split=json.loads((work/'episode_split.json').read_text())
    ids=set(split['train_episodes']+split['val_episodes'])
    assert sorted(ids)==list(range(len(ids)))
    info=json.loads((ds/'meta/info.json').read_text())
    keys=proof['camera_keys']
    for k in list(info['features']):
        if info['features'][k]['dtype']=='video' and k not in keys:
            del info['features'][k]
    for eid in sorted(ids):
        kwargs=dict(episode_index=eid,episode_chunk=eid//info['chunks_size'])
        files=[info['data_path'].format(**kwargs)]+[info['video_path'].format(video_key=k,**kwargs) for k in keys]
        for name in files:
            dest=view/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.is_symlink():dest.symlink_to(ds/name)
    rows=[json.loads(line) for line in (ds/'meta/episodes.jsonl').read_text().splitlines()]
    info.update(total_episodes=len(ids),total_frames=sum(e['length'] for e in rows if e['episode_index'] in ids),total_videos=len(keys)*len(ids),splits={'train':f'0:{len(ids)}'})
    (view/'meta/info.json').write_text(json.dumps(info,indent=2)+'\n')
    for name,key in [('episodes.jsonl','episode_index'),('episodes_stats.jsonl','episode_index'),('gripper_open_close_segments.jsonl','episode')]:
        source=ds/'meta'/name
        if source.exists():
            lines=[line for line in source.read_text().splitlines() if json.loads(line)[key] in ids]
            (view/'meta'/name).write_text('\n'.join(lines)+'\n')
    for name in ['tasks.jsonl','gripper_open_close_layer.json','gripper_norm.json']:
        dest=view/'meta'/name
        if not dest.is_symlink(): dest.symlink_to(ds/'meta'/name)
    shutil.copyfile(work/'episode_split.json',view/'meta/episode_split.json')
    cfg=yaml.safe_load(yaml.safe_dump(base))
    parent=Path(base['pytorch_weight_path']).parent.name.replace('_losspending_step','_step')
    cfg.update(exp_name=f'{parent}_{ident}_cty18_delta20_grip2_release2_sample1_bs192_monitor20_epochs100_losspending',checkpoint_base_dir='/workspace/outputs/pen72_delta20',assets_base_dir=str(work))
    cfg['data'].update(repo_id=str(view),assets=dict(assets_dir=str(work),asset_id='.'),delta_action_dims=[20],val_ratio=.1,val_seed=42)
    cfg['action_dim_guard']={'needed':False}
    cfg['curation_switch']={'needed':False,'loss_lt':None}
    (work/'train.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
