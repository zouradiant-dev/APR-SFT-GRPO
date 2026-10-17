"""Single actor LoRA and fixed SFT reference; extracted from the completed runs."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
VERSION = 'single-adapter-development-v1'
ACTOR = 'default'
REFERENCE = 'frozen_sft'

def actor_fingerprint(state):
    import torch
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode('utf-8'))
        h.update(str((tuple(value.shape), value.dtype)).encode('ascii'))
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class TrainingClock:
    """Optimizer-loop wall time; excludes loading, save, log and evaluation."""
    def __init__(self, limit=None, previous=None, now=time.perf_counter):
        if limit is not None and limit <= 0:
            raise ValueError('Positive time limit required')
        self.limit = limit
        self.now = now
        self.elapsed = float((previous or {}).get('elapsed_seconds', 0))
        self.steps = int((previous or {}).get('completed_steps', 0))
        self.started = None
        self.last_step_seconds = 0.0

    def begin(self):
        if self.started is not None:
            raise RuntimeError('Step already started')
        self.started = self.now()

    def end(self, step):
        if self.started is None or step != self.steps + 1:
            raise RuntimeError('Nonsequential optimizer step')
        self.last_step_seconds = max(0.0, self.now() - self.started)
        self.elapsed += self.last_step_seconds
        self.steps = step
        self.started = None
        return self.limit is not None and self.elapsed >= self.limit

    def state(self):
        return {'completed_steps': self.steps, 'elapsed_seconds': self.elapsed,
                'limit_seconds': self.limit, 'last_step_seconds': self.last_step_seconds,
                'budget_reached': self.limit is not None and self.elapsed >= self.limit,
                'metric': 'optimizer_loop_wall_seconds_including_reward_execution'}


def budget_callback(clock, output, run_id):
    import torch
    from transformers import TrainerCallback
    from .common import write_json

    class BudgetCallback(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if clock.limit is not None and clock.elapsed >= clock.limit:
                raise RuntimeError('Budget already exhausted before resume')
            if args.device.type=='cuda':torch.cuda.synchronize(args.device)
            clock.begin()

        def on_step_end(self, args, state, control, **kwargs):
            if args.device.type=='cuda':torch.cuda.synchronize(args.device)
            reached = clock.end(state.global_step)
            item = {'run_id': run_id, 'step': state.global_step, **clock.state()}
            with (Path(output)/'budget_audit.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(item, allow_nan=False)+'\n')
            if reached:
                control.should_training_stop = True

        def on_save(self, args, state, control, **kwargs):
            write_json(Path(output)/f'checkpoint-{state.global_step}'/'budget_state.json', clock.state())

    return BudgetCallback()


def actor_guard_callback():
    from transformers import TrainerCallback
    class ActorGuard(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            check_actor(model)
            if not any(p.grad is not None for p in model.parameters() if p.requires_grad):
                raise RuntimeError('No actor gradients; check reference-context wiring')
    return ActorGuard()


def check_actor(model, expected_rank=16):
    configs = model.peft_config
    if configs[ACTOR].r != expected_rank:
        raise ValueError('Actor rank differs')
    if model.active_adapter != ACTOR:
        raise ValueError('Actor adapter must be active')
    names = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if 'lora_' not in name or '.default.' not in name:
                raise ValueError('Unexpected trainable parameter: '+name)
            names.append(name)
    if not names:
        raise ValueError('No trainable actor LoRA')
    for module in model.modules():
        if getattr(module, 'merged_adapters', []):
            raise ValueError('Merged adapter would increase actor capacity')
    return names


def install_fixed_sft_reference(model, source):
    """TRL0.18.2 calls disable_adapter for KL; use a frozen SFT snapshot there.

    The snapshot is never coactivated with the actor. Base weights are shared,
    while the policy remains a single rank16 adapter. Restore gradient flags
    even after an exception because PEFT set_adapter makes an adapter trainable.
    """
    import importlib.metadata
    from peft import get_peft_model_state_dict
    if importlib.metadata.version('trl') != '0.18.2' or importlib.metadata.version('peft') != '0.15.2':
        raise RuntimeError('Fixed-reference context is audited for TRL0.18.2 / PEFT0.15.2')
    if REFERENCE in model.peft_config:
        raise ValueError('Reference adapter already exists')
    model.load_adapter(str(source), adapter_name=REFERENCE, is_trainable=False)
    model.set_adapter(ACTOR)
    for name, p in model.named_parameters():
        p.requires_grad_('lora_' in name and '.default.' in name)
    frozen = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model, adapter_name=REFERENCE).items()}
    original_save = model.save_pretrained
    audit = {'version': VERSION, 'reference_context_calls': 0,
             'reference_policy': 'fixed SFT adapter on original Qwen base',
             'actor_rank': model.peft_config[ACTOR].r, 'reference_rank': model.peft_config[REFERENCE].r,
             'reference_is_additional_policy_capacity': False}

    @contextmanager
    def fixed_reference():
        if model.active_adapter != ACTOR:
            raise RuntimeError('Unexpected nested/foreign reference context')
        flags = {name: p.requires_grad for name, p in model.named_parameters()}
        try:
            model.set_adapter(REFERENCE)
            for p in model.parameters():
                p.requires_grad_(False)
            audit['reference_context_calls'] += 1
            yield
        finally:
            model.set_adapter(ACTOR)
            for name, p in model.named_parameters():
                p.requires_grad_(flags[name])

    def save_actor(*args, **kwargs):
        kwargs['selected_adapters'] = [ACTOR]
        return original_save(*args, **kwargs)

    model.disable_adapter = fixed_reference
    model.save_pretrained = save_actor

    def verify():
        import torch
        current = get_peft_model_state_dict(model, adapter_name=REFERENCE)
        if set(current) != set(frozen) or any(not torch.equal(v.detach().cpu(), frozen[k]) for k, v in current.items()):
            raise RuntimeError('Frozen SFT reference changed')
        check_actor(model)
        return {**audit, 'reference_unchanged': True}

    verify()
    return verify
