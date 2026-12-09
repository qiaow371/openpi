"""Measure held-out FAST teacher-forced top-1 accuracy, one full action block per validation episode."""
import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import jax
import safetensors.torch


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');args=ap.parse_args()
    sys.path.insert(0,str(args.repo/'src'));sys.path.insert(0,str(args.repo/'scripts'))
    sys.path.insert(0,str(args.repo/'cigia_lerobot/src'));sys.path.insert(0,str(args.repo/'packages/openpi-client/src'))
    from train_from_yaml import load_train_config
    from train_pytorch import load_pytorch_weight_path
    from openpi.training import data_loader as dl
    from openpi.models import model as model_types
    from openpi.models.tokenizer import FASTTokenizer
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
    cfg,_=load_train_config(args.repo/'configs/train_pi05_mix112_r1_fast.yaml')
    cfg=dataclasses.replace(cfg,batch_size=1,num_workers=0)
    if os.environ.get('FAST_GATE_DATA_ROOT'):
        data_root=os.environ['FAST_GATE_DATA_ROOT']
        cfg=dataclasses.replace(cfg,data=dataclasses.replace(cfg.data,repo_id=data_root,assets=dataclasses.replace(cfg.data.assets,assets_dir=str(args.checkpoint.parent/'assets'))))
        object.__setattr__(cfg.model,'fast_tokenizer_path',os.environ['FAST_GATE_TOKENIZER'])
    data_cfg=cfg.data.create(cfg.assets_dirs,cfg.model)
    print('Using norm assets', cfg.data.assets.assets_dir, flush=True)
    train,val=dl.load_episode_split(str(data_cfg.repo_id),.1,42)
    assert len(val)==172 and not set(train)&set(val)
    root=Path(data_cfg.repo_id)
    episodes=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines()]
    manifest={r['episode_index']:r for r in [json.loads(x) for x in (root/'meta/merge_manifest.jsonl').read_text().splitlines()]}
    plan=[];offset=0
    for row in episodes:
        ep=row['episode_index'];n=row['length']
        if ep in val:
            assert n>=50,(ep,n)
            frame=(n-50)//2
            plan.append({'episode':ep,'frame_index':frame,'global_index':offset+frame,'source':manifest[ep]['source'],'task_index':manifest[ep]['task_index']})
        offset+=n
    assert len(plan)==172
    # Round-robin sources so partial progress covers all five original datasets.
    groups={}
    for item in plan:groups.setdefault(item['source'],[]).append(item)
    plan=[group[i] for i in range(max(map(len,groups.values()))) for group in groups.values() if i<len(group)]
    raw=dl.create_torch_dataset(data_cfg,50,cfg.model)
    dataset=dl.transform_dataset(raw,data_cfg,action_horizon=50)
    tok=FASTTokenizer(max_len=512,fast_tokenizer_path=cfg.model.fast_tokenizer_path)
    mapped=tok._act_tokens_to_paligemma_tokens(np.array([0,2047]))
    low,high=int(mapped.min()),int(mapped.max())
    object.__setattr__(cfg.model,'dtype','float32' if args.device=='cpu' else cfg.pytorch_training_precision)
    print('Building model on',args.device,'FAST ID range',low,high,flush=True)
    from transformers.modeling_utils import no_init_weights
    with no_init_weights():
        model=PI0Pytorch(cfg.model)
    model.paligemma_with_expert.paligemma.tie_weights()
    pg=model.paligemma_with_expert.paligemma
    assert pg.get_input_embeddings().weight.data_ptr()==pg.lm_head.weight.data_ptr(), 'PaliGemma embedding/head must be tied before checkpoint loading'
    if os.environ.get('FAST_GATE_WAIT_CHECKPOINT')=='1':
        print('Preflight and shared embeddings verified; waiting for checkpoint SHA256',flush=True)
        while not (args.checkpoint/'verified.sha256').exists():time.sleep(2)
    load_pytorch_weight_path(model,str(args.checkpoint),device='cpu')
    if os.environ.get('FAST_GATE_VLM_ONLY')=='1':
        assert args.device.startswith('cuda') and torch.cuda.device_count()==1
        free,total=torch.cuda.mem_get_info(0)
        assert free>=12*1024**3, f'Not enough unused memory: {free}'
        torch.cuda.set_per_process_memory_fraction(0.08,0)
        print('Evaluation GPU allocator hard cap bytes',int(total*.08),'free bytes',free,flush=True)
        model.paligemma_with_expert.paligemma.to(args.device)
        model.eval()
    else:
        model=model.to(args.device).eval()
    assert pg.get_input_embeddings().weight.data_ptr()==pg.lm_head.weight.data_ptr()
    totals={'correct':0,'tokens':0,'postfix_correct':0,'postfix_tokens':0};by_source={};current={}
    def hook(module,inputs,logits):
        obs=current['observation'];targets=obs.fast_tokens;loss_mask=obs.fast_loss_mask.bool()&obs.fast_token_mask.bool()
        fast_mask=loss_mask&(targets>=low)&(targets<=high)
        assert torch.isfinite(logits).all(), 'Non-finite logits'
        prediction=logits.argmax(-1)
        m={'correct':int(((prediction==targets)&fast_mask).sum()),'tokens':int(fast_mask.sum()),'postfix_correct':int(((prediction==targets)&loss_mask).sum()),'postfix_tokens':int(loss_mask.sum())}
        assert m['tokens']>0
        current['metrics']=m
    handle=model.paligemma_with_expert.paligemma.lm_head.register_forward_hook(hook)
    args.output.parent.mkdir(parents=True,exist_ok=True);started=time.monotonic();rows=[]
    def save(final=False):
        accuracy=totals['correct']/totals['tokens'] if totals['tokens'] else None
        result={'checkpoint':str(args.checkpoint),'checkpoint_step':19728,'evaluation':'teacher_forced_full_vocabulary_top1_FAST_action_tokens_only','sampling':'one midpoint with a complete 50-step action block per each of the 172 held-out episodes; original split seed=42','device':args.device,'compute_precision':'float32' if args.device=='cpu' else cfg.pytorch_training_precision,'evaluated_episodes':len(rows),'planned_episodes':len(plan),'complete':final,'fast_vocab_size':2048,'chance_accuracy':1/2048,'fast_id_range':[low,high],'fast_token_accuracy':accuracy,'gate_pass_on_sample':accuracy>1/2048 if accuracy is not None else None,'elapsed_seconds':time.monotonic()-started,'totals':totals,'by_source':by_source,'rows':rows}
        tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');tmp.replace(args.output)
    try:
        with torch.inference_mode():
            for i,item in enumerate(plan,1):
                sample=dataset[item['global_index']]
                batch=jax.tree.map(lambda x:torch.as_tensor(x).to(args.device),dl._collate_fn([sample]))
                obs=model_types.Observation.from_dict(batch);current['observation']=obs
                ce=model._fast_cross_entropy(obs);metrics=current.pop('metrics')
                for k,v in metrics.items():totals[k]+=v
                group=by_source.setdefault(item['source'],{'correct':0,'tokens':0,'episodes':0});group['correct']+=metrics['correct'];group['tokens']+=metrics['tokens'];group['episodes']+=1
                rows.append(item|metrics|{'postfix_ce':float(ce)})
                save()
                print(json.dumps({'episodes':i,'of':len(plan),'accuracy':totals['correct']/totals['tokens'],'tokens':totals['tokens'],'elapsed_s':time.monotonic()-started,'ce':float(ce)}),flush=True)
        save(final=True)
    finally:handle.remove()
    print('COMPLETE',args.output,flush=True)
if __name__=='__main__':main()
