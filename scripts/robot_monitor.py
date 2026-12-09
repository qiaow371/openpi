"""Detached training diagnostics and low-frequency sampled-action validation.

No model-specific objective is modified. CTY adapter supplies real dimensions and
finite loaders. All persistent files are rank-zero owned. Physical metrics are
subset diagnostics, not deployment approval or hardware tracking measurements.
"""
from __future__ import annotations
import contextlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist


def distributed():
    return dist.is_available() and dist.is_initialized()


def rank():
    return dist.get_rank() if distributed() else 0


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')


def finite_or_none(value):
    return value if math.isfinite(value) else None


class ErrorAccumulator:
    """Sufficient statistics; mask is boolean and broadcastable to [B,H,D]."""
    def __init__(self, horizon, dims, device, tolerances=None):
        self.horizon, self.dims = horizon, dims
        self.sums = torch.zeros((5, horizon, dims), dtype=torch.float32, device=device)
        self.maxima = torch.zeros((horizon, dims), dtype=torch.float32, device=device)
        self.any_counts = torch.zeros(2, device=device)
        self.tolerances = None if tolerances is None else torch.as_tensor(tolerances, device=device)
        if self.tolerances is not None:
            if self.tolerances.shape != (dims,) or not bool((torch.isfinite(self.tolerances) & (self.tolerances > 0)).all()):
                raise ValueError('tolerances must have one finite positive value per real dimension')
        self.worst = None

    @torch.no_grad()
    def update(self, errors, mask=None, ids=None, locate=False):
        e = errors.detach().float()
        if tuple(e.shape[1:]) != (self.horizon, self.dims):
            raise ValueError(f'bad error shape {tuple(e.shape)}')
        valid = torch.ones_like(e, dtype=torch.bool) if mask is None else torch.broadcast_to(mask.bool(), e.shape)
        finite = torch.isfinite(e)
        good = valid & finite
        a = torch.where(good, e.abs(), 0)
        self.sums[0] += a.sum(0)
        self.sums[1] += a.square().sum(0)
        self.sums[2] += good.sum(0)
        self.sums[3] += (valid & ~finite).sum(0)
        if self.tolerances is not None:
            exceed = good & (a > self.tolerances)
            self.sums[4] += exceed.sum(0)
            # Only fully observed vectors count in the any-joint denominator.
            complete = good.all(-1)
            self.any_counts[0] += (exceed.any(-1) & complete).sum()
            self.any_counts[1] += complete.sum()
        if e.shape[0]:
            self.maxima = torch.maximum(self.maxima, a.amax(0))
        if locate and e.numel():
            # Physical subset only; never synchronize every training microbatch.
            k = int(a.argmax().item())
            b, rem = divmod(k, self.horizon*self.dims)
            h, j = divmod(rem, self.dims)
            val = float(a[b,h,j])
            if bool(good[b,h,j]) and (self.worst is None or val > self.worst['absolute_error']):
                self.worst = {'absolute_error':val, 'horizon_index':h,'dimension':j,
                              'source':ids[b] if ids else {'batch_index':b, 'source_metadata':'unavailable'},'rank':rank()}

    def finish(self):
        sums, maxima, any_counts = self.sums.clone(), self.maxima.clone(), self.any_counts.clone()
        worst = self.worst
        if distributed():
            dist.all_reduce(sums)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            dist.all_reduce(any_counts)
            gathered = [None]*dist.get_world_size()
            dist.all_gather_object(gathered, worst)
            worst = max((x for x in gathered if x is not None), key=lambda x:x['absolute_error'], default=None)
        s, mx, ac = sums.cpu().numpy(), maxima.cpu().numpy(), any_counts.cpu().numpy()
        count = s[2].sum(0)
        def ratios(num, den, sqrt=False):
            return [None if n == 0 else float(math.sqrt(v/n) if sqrt else v/n) for v,n in zip(num,den)]
        return {'valid_count':count.tolist(), 'absolute_sum':s[0].sum(0).tolist(),
                'square_sum':s[1].sum(0).tolist(), 'mae':ratios(s[0].sum(0),count),
                'rmse':ratios(s[1].sum(0),count,True),
                'max_abs':[float(mx[:,j].max()) if count[j] else None for j in range(self.dims)],
                'nonfinite_count':s[3].sum(0).tolist(),
                'horizon_rmse':ratios(s[1].sum(-1),s[2].sum(-1),True),
                'exceedance_rate':None if self.tolerances is None else ratios(s[4].sum(0),count),
                'any_dimension_exceedance_rate':None if self.tolerances is None or ac[1] == 0 else float(ac[0]/ac[1]),
                'tolerance_status':'not_configured' if self.tolerances is None else 'configured',
                'worst':worst}


class DecisionState:
    """Pure state machine: warnings never imply early stop."""
    def __init__(self, config, state=None):
        self.config = config
        self.state = state or {'schema':1,'best':None,'best_step':None,'bad_checks':0,
                               'patience_best':None,'checks':0,'dim_previous':None,'dim_streaks':[], 'last_step':None}

    def observe(self, step, value, dims):
        s, c = self.state, self.config
        if s['last_step'] is not None and step <= s['last_step']:
            raise ValueError('validation steps must increase; restore matching checkpoint monitor state')
        s['last_step'] = step
        s['checks'] += 1
        if not math.isfinite(value):
            return {'stop':False,'warning':'nonfinite_validation','improved':False,'reason':'invalid_metric'}
        improved = s['best'] is None or value < s['best']
        significant = s['patience_best'] is None or value < s['patience_best']-c['min_delta']
        if significant: s['patience_best'] = value
        if improved:
            s['best'],s['best_step'] = value,step
        if step < c['min_steps'] or significant:
            s['bad_checks'] = 0
        else:
            s['bad_checks'] += 1
        previous = s['dim_previous']
        streaks = s['dim_streaks'] or [0]*len(dims)
        if previous is not None:
            streaks = [streaks[j]+1 if p is not None and v is not None and v > p*(1+c['warn_relative'])+c['warn_absolute'] else 0
                       for j,(p,v) in enumerate(zip(previous,dims))]
        s['dim_previous'],s['dim_streaks'] = dims,streaks
        warnings = [j for j,n in enumerate(streaks) if n >= c['warn_patience']]
        recommend = step >= c['min_steps'] and s['bad_checks'] >= c['patience']
        return {'improved':improved,'significant_improvement':significant,
                'warning_dimensions':warnings,'recommend_stop':recommend,
                'stop':recommend and c['early_stop_mode']=='patience',
                'reason':'validation_plateau' if recommend else 'continue',
                'bad_checks':s['bad_checks'],'best_valid_loss':s['best'],'best_step':s['best_step']}


@contextlib.contextmanager
def fixed_rng(seed, device):
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [torch.device(device).index or 0] if torch.device(device).type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        # Seed only the local accelerator, not every device visible to each rank.
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]): torch.cuda.manual_seed(seed)
        random.seed(seed); np.random.seed(seed % (2**32))
        try: yield
        finally:
            random.setstate(py_state); np.random.set_state(np_state)


class RobotMonitor:
    def __init__(self, checkpoint_dir, horizon, names, device, config_path=None):
        self.root = Path(checkpoint_dir)
        self.horizon,self.names,self.device = horizon,list(names),device
        self.config = {'early_stop_mode':'off','min_delta':1e-5,'patience':5,'min_steps':500,
                       'warn_relative':0.2,'warn_absolute':1e-4,'warn_patience':3,
                       'physical_every_validations':5,'physical_samples':16,'sampling_steps':10,
                       'seed':20261107,'tolerances':None,'units':None,'action_semantics':None}
        config_path = os.environ.get('PI05_ROBOT_MONITOR_CONFIG', config_path)
        if config_path:
            override = json.loads(Path(config_path).read_text())
            unknown = set(override)-set(self.config)
            if unknown: raise ValueError(f'unknown monitor settings: {unknown}')
            self.config.update(override)
        c=self.config
        if c['early_stop_mode'] not in ('off','patience','legacy'): raise ValueError('invalid early_stop_mode')
        for k in ('patience','warn_patience','physical_every_validations','physical_samples','sampling_steps'):
            if not isinstance(c[k],int) or c[k]<1: raise ValueError(k)
        for k in ('min_delta','warn_relative','warn_absolute','min_steps'):
            if not math.isfinite(c[k]) or c[k]<0: raise ValueError(k)
        import action_monitor
        c['units'] = action_monitor.monitor_units(names, c['units'], bool(os.getenv('PI05_ROBOT_MONITOR_CONFIG')))
        ErrorAccumulator(horizon,len(names),device,c['tolerances'])
        self.decisions = DecisionState(c)
        self.windows = {}
        self.current_step = 0
        self.steps_per_epoch = None
        self.last_decision = None
        self.last_validation = None
        self.pending_best = False
        self.restore_status = 'fresh'
        if rank()==0:
            atomic_json(self.root/'monitor_config.json',{'config':c,'names':names,'objective':'FM velocity MSE','schema':1})

    def restore(self, checkpoint, step):
        path=Path(checkpoint)/'robot_monitor_state.json'
        self.current_step=step
        if path.is_file():
            saved=json.loads(path.read_text())
            if saved['checkpoint_step']!=step or saved['config']!=self.config or saved['names']!=self.names:
                raise ValueError('monitor checkpoint/config mismatch; explicit reset required')
            self.decisions=DecisionState(self.config,saved['decision_state'])
            self.restore_status='checkpoint_snapshot'
        else:
            self.restore_status='legacy_checkpoint_no_monitor_state_reset'
        if rank()==0:
            append_json(self.root/'monitor_events.jsonl',{'event':'restore','step':step,'status':self.restore_status})

    @torch.no_grad()
    def objective(self, losses, split, step):
        real=losses.detach().float()[...,:len(self.names)]
        # Inputs are unreduced squared velocity errors. sqrt -> absolute velocity
        # residual, allowing the same accumulator without claiming physical units.
        if split not in self.windows:
            self.windows[split]=ErrorAccumulator(self.horizon,len(self.names),self.device)
        self.windows[split].update(torch.sqrt(real))
        self.current_step=step

    def flush(self, split, step, extra=None):
        acc=self.windows.pop(split,ErrorAccumulator(self.horizon,len(self.names),self.device))
        result=acc.finish()
        row={'schema':1,'split':split,'step':step,'epoch':step/self.steps_per_epoch if self.steps_per_epoch else None,'names':self.names,'objective':'FM velocity MSE',
             'units':'normalized_velocity_squared','world_size':dist.get_world_size() if distributed() else 1,
             'dim_loss':[None if n==0 else s/n for s,n in zip(result['square_sum'],result['valid_count'])],
             'loss_sum':result['square_sum'],'valid_count':result['valid_count'],
             'max_element_loss':[None if x is None else x*x for x in result['max_abs']],
             'horizon_loss':[None if x is None else x*x for x in result['horizon_rmse']],
             'nonfinite_count':result['nonfinite_count'],**(extra or {})}
        if rank()==0: append_json(self.root/'monitor_objective.jsonl',row)
        return row

    def check_finite(self, value, step, kind):
        bad=(~torch.isfinite(torch.as_tensor(value,device=self.device))).any().to(torch.int32)
        local_bad=bad.clone()
        if distributed(): dist.all_reduce(bad,op=dist.ReduceOp.MAX)
        if bool(bad.item()):
            flags=[local_bad]
            if distributed():
                flags=[torch.zeros_like(local_bad) for _ in range(dist.get_world_size())]
                dist.all_gather(flags,local_bad)
            offending_ranks=[i for i,flag in enumerate(flags) if bool(flag.item())]
            if rank()==0:
                atomic_json(self.root/'monitor_abort.json',{'step':step,'reason':'nonfinite_'+kind,
                            'offending_ranks':offending_ranks,'optimizer_update_performed':False,'recovery':'use last completed checkpoint; inspect failing batch'})
            raise FloatingPointError(f'nonfinite {kind} on one or more ranks at step {step}')

    def start_validation(self, loader, step):
        self.validation_started=time.monotonic()
        self.validation_step=step
        self.valid_loader=loader
        self.physical_due=(self.decisions.state['checks'] % self.config['physical_every_validations']==0)
        self.physical=ErrorAccumulator(self.horizon,len(self.names),self.device,self.config['tolerances'])
        self.physical_samples=0
        self.physical_seconds=0.0
        self.physical_status='scheduled' if self.physical_due else 'not_due'
        n=len(loader._finite_dataset)
        self.selected=set(np.linspace(0,n-1,min(n,self.config['physical_samples']),dtype=int).tolist()) if n else set()

    @torch.no_grad()
    def sample_validation(self, model, observation, actions):
        if not self.physical_due: return
        selected=[i for i,idx in enumerate(self.valid_loader.current_indices) if idx in self.selected]
        if not selected: return
        if self.config['units'] is None or self.config['action_semantics']!='joint_delta_same_anchor_absolute_gripper':
            self.physical_status='unavailable_unverified_action_semantics'
            return
        import jax
        from openpi.transforms import Unnormalize
        dc=self.valid_loader.data_config()
        if dc.norm_stats is None:
            self.physical_status='unavailable_norm_stats'; return
        # Use the production inverse-normalization. Joint deltas on prediction
        # and target share the same anchor, so subtraction cancels that anchor.
        inverse=Unnormalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm,strict=False)
        # Reuse the deployment Policy.infer boundary (one observation per call).
        # Loader observations are already transformed: do not normalize them twice.
        from openpi.policies.policy import Policy
        policy=Policy(model, transforms=(), output_transforms=(inverse,),
                      sample_kwargs={'num_steps':self.config['sampling_steps']},
                      pytorch_device=str(self.device), is_pytorch=True)
        policy._sample_actions=getattr(model.sample_actions, '_torchdynamo_orig_callable', model.sample_actions)
        started=time.monotonic()
        if torch.device(self.device).type=='cuda': torch.cuda.synchronize(self.device)
        predictions=[]
        with fixed_rng(self.config['seed']+rank()+1000,self.device):
            for i in selected:
                inputs=jax.tree.map(lambda x:x[i].detach().cpu().numpy() if isinstance(x,torch.Tensor) else x,
                                    observation.to_dict())
                predictions.append(policy.infer(inputs)['actions'][...,:len(self.names)])
        pred=np.stack(predictions)
        target=inverse({'actions':actions[selected].detach().float().cpu().numpy()})['actions'][...,:len(self.names)]
        errors=torch.as_tensor(pred-target,device=self.device)
        ids=[self.valid_loader.source_id(self.valid_loader.current_indices[i]) for i in selected]
        self.physical.update(errors,ids=ids,locate=True)
        self.physical_samples+=len(selected)
        self.physical_seconds+=time.monotonic()-started
        self.physical_status='measured'

    def end_validation(self, value, step):
        row=self.flush('valid',step)
        counts=row['valid_count']
        # Physical moments are local until finish; empty ranks still participate.
        physical=self.physical.finish()
        sample_count=torch.tensor(self.physical_samples,device=self.device)
        cost=torch.tensor(self.physical_seconds,device=self.device)
        if distributed():
            dist.all_reduce(sample_count);dist.all_reduce(cost,op=dist.ReduceOp.MAX)
        if value is None or not all(counts) or any(row['nonfinite_count']):
            self.last_decision={'stop':False,'reason':'invalid_or_empty_validation','improved':False}
        else:
            self.last_decision=self.decisions.observe(step,float(value),row['dim_loss'])
        self.pending_best=bool(self.last_decision.get('improved'))
        self.last_validation={'step':step,'epoch':step/self.steps_per_epoch if self.steps_per_epoch else None,'valid_loss':None if value is None else finite_or_none(float(value)),
             'decision':self.last_decision,'physical':physical,
             'physical_samples':int(sample_count.item()),'physical_population':len(self.valid_loader._finite_dataset),
             'physical_status':'measured' if sample_count.item()>0 else self.physical_status,
             'physical_units':self.config['units'],'action_semantics':self.config['action_semantics'],
             'physical_seconds_slowest_rank':float(cost.item()),'validation_seconds':time.monotonic()-self.validation_started,
             'sampling_steps':self.config['sampling_steps'],'seed':self.config['seed'],
             'deployment_acceptance':'not_assessed','restore_status':self.restore_status}
        if rank()==0:
            append_json(self.root/'monitor_validation.jsonl',self.last_validation)
            atomic_json(self.root/'monitor_state.json',self.snapshot(step))
            if physical['any_dimension_exceedance_rate'] is not None and physical['any_dimension_exceedance_rate']>0:
                append_json(self.root/'monitor_events.jsonl',{'event':'sampled_action_tolerance_exceeded','step':step,'physical':physical,'automatic_stop':False})
            if any(physical['nonfinite_count']):
                append_json(self.root/'monitor_events.jsonl',{'event':'nonfinite_sampled_action','step':step,'automatic_stop':False})
            if self.last_decision.get('warning_dimensions'):
                append_json(self.root/'monitor_events.jsonl',{'event':'persistent_dimension_deterioration',**self.last_validation})
        return self.last_decision['stop']

    def snapshot(self,step):
        return {'schema':1,'checkpoint_step':step,'config':self.config,'names':self.names,
                'decision_state':self.decisions.state,'last_validation':self.last_validation}


class FiniteValidation:
    """No sampler padding/drop_last, and no DDP-forward collectives on uneven tails."""
    def __init__(self, old):
        self.old=old
        original=old._data_loader.torch_loader
        self._finite_dataset=original.dataset
        self.indices=list(range(rank(),len(original.dataset),dist.get_world_size() if distributed() else 1))
        self.batch_size=original.batch_size
        self.loader=torch.utils.data.DataLoader(torch.utils.data.Subset(original.dataset,self.indices),
                      batch_size=self.batch_size,shuffle=False,num_workers=0,
                      collate_fn=original.collate_fn,drop_last=False)
        self.current_indices=[]

    def data_config(self): return self.old.data_config()

    def __iter__(self):
        import jax
        from openpi.training import data_loader as dl
        from openpi.models import model as model_lib
        for k,batch in enumerate(self.loader):
            batch=jax.tree.map(torch.as_tensor,batch)
            self.current_indices=self.indices[k*self.batch_size:(k+1)*self.batch_size]
            self._debug_loss_cats=dl._unpack_loss_cats(batch,self.data_config())
            yield model_lib.Observation.from_dict(batch),batch['actions']

    def source_id(self,index):
        result={'validation_dataset_index':int(index),'repo_id':str(self.data_config().repo_id)}
        base=self._finite_dataset; idx=int(index)
        while hasattr(base,'_dataset') or isinstance(base,torch.utils.data.Subset):
            if isinstance(base,torch.utils.data.Subset):
                idx=int(base.indices[idx]);base=base.dataset
            else:
                if hasattr(base,'_indices'): idx=int(base._indices[idx])
                base=base._dataset
        if getattr(base,'_sample_indices',None) is not None: idx=int(base._sample_indices[idx])
        result['source_row_index']=idx
        hf=getattr(base,'hf_dataset',None)
        if hf is None:
            result['source_metadata']='unavailable'
        else:
            # Select only scalar columns: no image/video decoder invocation.
            row=hf.select_columns(['episode_index','frame_index','timestamp'])[idx]
            for key,value in row.items(): result[key]=value.item() if hasattr(value,'item') else value
        return result


def install(training, config_path):
    """Install once, after legacy experiment wrappers, before train_from_yaml.main."""
    if getattr(training,'_robot_monitor_installed',False): raise RuntimeError('monitor already installed')
    training._robot_monitor_installed=True
    training._robot_monitor=None
    def init(config,device):
        names=training._probe_names(training._probe_n_real(config.model.action_dim))
        if getattr(config.data, 'interleave_grippers', False):
            if len(names) == 16:
                names = list(training.DIM_NAMES)
            elif len(names) > 16 and names[14:16] == ['gripper', 'right_gripper']:
                # The transform interleaves the two grippers and preserves every trailing axis.
                names = list(training.DIM_NAMES[:16]) + names[16:]
                training.DIM_NAMES = names.copy()
                training._TB_DIM_NAMES = names.copy()
                training._PROBE_LAYOUT.update(names=names, source='interleaved training actions')
                if rank() == 0:
                    training._probe_write_connect(str(config.checkpoint_dir), training._PROBE_LAYOUT)
            else:
                raise ValueError('Interleaving requires identified left and right grippers at raw indices 14 and 15')
        training._robot_monitor=RobotMonitor(config.checkpoint_dir,config.model.action_horizon,names,device,config_path)
        training._robot_monitor.steps_per_epoch=training._schedule.steps_per_epoch_from_config(config)
    training._init_robot_monitor=init
    original_valid=training._run_valid_loss
    def valid(model,loader,device,use_ddp,is_main,step,steps_per_epoch,checkpoint_dir,flow_loss='pi05'):
        monitor=training._robot_monitor
        finite=FiniteValidation(loader)
        raw=training._unwrap_model(model)
        # Training mode and RNG are restored even on validation exceptions.
        with fixed_rng(monitor.config['seed']+rank(),device):
            monitor.start_validation(finite,step)
            value=original_valid(raw,finite,device,use_ddp,is_main,step,steps_per_epoch,checkpoint_dir,flow_loss)
            monitor.end_validation(value,step)
        return value
    training._run_valid_loss=valid
    original_observe=training._observe_valid_loss
    def observe(state,step,value,*args,**kwargs):
        monitor=training._robot_monitor
        mode=monitor.config['early_stop_mode']
        if mode=='legacy': return original_observe(state,step,value,*args,**kwargs)
        # Populate fields used by the existing graceful-save/exit path.
        state.update(best=monitor.decisions.state['best'],best_step=monitor.decisions.state['best_step'],later=[])
        return bool(monitor.last_decision and monitor.last_decision['stop'])
    training._observe_valid_loss=observe
    original_load=training.load_checkpoint
    def load(model,optimizer,checkpoint_dir,device,**kwargs):
        step=original_load(model,optimizer,checkpoint_dir,device,**kwargs)
        # Directory names may be epochs, whereas load returns optimizer step.
        last=training._train_log.get_checkpoints_dir(checkpoint_dir)/'last'
        source=last.resolve() if last.exists() else training._train_log.resolve_step_dir(checkpoint_dir,step,kwargs.get('total_steps'))
        metadata=source/'training_state/metadata.pt'
        if metadata.exists() and torch.load(metadata,map_location='cpu',weights_only=False).get('global_step')!=step:
            raise ValueError('checkpoint link and restored optimizer step disagree')
        training._robot_monitor.restore(source,step)
        return step
    training.load_checkpoint=load
    original_save=training.save_checkpoint
    committed_steps=set()
    def save(model,optimizer,global_step,config,is_main,data_config):
        # Pre-validation and post-validation at the same step share weights.
        # Only refresh monitor metadata after validation; never rewrite its recovery copy.
        result=None
        if global_step not in committed_steps:
            result=original_save(model,optimizer,global_step,config,is_main,data_config)
        if not is_main: return result
        if not ((global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps-1):
            return result
        monitor=training._robot_monitor
        root=training._train_log.get_checkpoints_dir(config.checkpoint_dir)
        last=root/'last'
        if not last.exists(): return result
        source=last.resolve()
        metadata=source/'training_state/metadata.pt'
        # Do not attach a future monitor snapshot to an older checkpoint.
        if not metadata.is_file(): return result
        saved=torch.load(metadata,map_location='cpu',weights_only=False)
        if saved.get('global_step')!=global_step: return result
        committed_steps.add(global_step)
        atomic_json(source/'robot_monitor_state.json',monitor.snapshot(global_step))
        if monitor.pending_best and monitor.decisions.state['best_step']==global_step:
            atomic_json(root/'monitor_best_valid.json',{'step':global_step,'valid_loss':monitor.decisions.state['best'],
                        'path':str(source),'deployment_acceptance':'not_assessed'})
            monitor.pending_best=False
        return result
    training.save_checkpoint=save
