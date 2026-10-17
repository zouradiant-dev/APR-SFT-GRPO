"""Finite-value guards and missing-observation bookkeeping for TRL 0.18.2."""
import importlib.metadata
import json
import math
from pathlib import Path

MONITOR_VERSION = 'masked-token-monitor-v1'
TOKEN_METRICS = ('kl','clip_ratio/low_mean','clip_ratio/low_min','clip_ratio/high_mean',
                 'clip_ratio/high_max','clip_ratio/region_mean')


def monitored_trainer_class():
    if importlib.metadata.version('trl') != '0.18.2':
        raise RuntimeError('Monitor audited against TRL 0.18.2 only')
    import torch
    from trl import GRPOTrainer

    class MonitoredGRPOTrainer(GRPOTrainer):
        def _compute_loss(self, model, inputs):
            active = int(inputs['completion_mask'].sum().item())
            mode = 'train' if self.model.training else 'eval'
            before = {k:len(self._metrics[mode].get(k, [])) for k in TOKEN_METRICS}
            loss = super()._compute_loss(model, inputs)
            finite = bool(torch.isfinite(loss.detach()).all())
            invalid = []
            for key in TOKEN_METRICS:
                values = self._metrics[mode].get(key, [])
                added = values[before[key]:]
                if any(not math.isfinite(x) for x in added):
                    invalid.append(key)
                    if active == 0:
                        # Undefined observations are absent, never substituted with zero.
                        del values[before[key]:]
                        if not values:
                            self._metrics[mode].pop(key, None)
            self._metrics[mode]['audit/active_completion_tokens'].append(float(active))
            self._metrics[mode]['audit/all_masked_microbatch_fraction'].append(float(active == 0))
            self._metrics[mode]['audit/token_metric_valid_microbatch_fraction'].append(float(active > 0 and not invalid))
            self._audit_sequence = getattr(self, '_audit_sequence', 0)+1
            event = {'monitor_version':MONITOR_VERSION, 'run_id':self._audit_run_id,
                     'microbatch':self._audit_sequence, 'optimizer_step':self.state.global_step,
                     'mode':mode, 'active_completion_tokens':active, 'loss_finite':finite,
                     'undefined_metrics':invalid if active == 0 else [],
                     'unexpected_nonfinite_metrics':invalid if active > 0 else []}
            with Path(self._audit_path).open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event,allow_nan=False)+'\n')
            if not finite or (active > 0 and invalid):
                raise RuntimeError('Nonfinite loss or token statistic with active tokens; see numerical_audit.jsonl')
            return loss

    return MonitoredGRPOTrainer


def guard_callback(audit_path=None, run_id=None):
    import torch
    from transformers import TrainerCallback

    class FiniteGuard(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            named = [(name,torch.isfinite(p.grad).all()) for name,p in model.named_parameters() if p.grad is not None]
            finite = not named or bool(torch.stack([x[1] for x in named]).all())
            bad = [] if finite else [name for name,check in named if not bool(check)]
            if audit_path is not None:
                with Path(audit_path).open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps({'monitor_version':MONITOR_VERSION,'run_id':run_id,
                                             'event':'pre_optimizer_gradient_check','optimizer_step':state.global_step,
                                             'checked_parameters':len(named),'gradients_finite':finite,
                                             'nonfinite_parameter_names':bad[:10]},allow_nan=False)+'\n')
            if not finite:
                raise RuntimeError('Nonfinite gradient before optimizer step: '+', '.join(bad[:3]))

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            missing = []
            for key,value in list(logs.items()):
                if isinstance(value,float) and not math.isfinite(value):
                    if key in ('loss','eval_loss','grad_norm'):
                        raise RuntimeError('Nonfinite critical training metric: '+key)
                    logs[key] = None
                    missing.append(key)
            if missing:
                logs['audit/missing_metrics'] = missing

    return FiniteGuard()
