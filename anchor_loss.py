"""Deterministic assertion-only replay, shared by hybrid and supervision ablation."""
import json
from pathlib import Path
import random

from masked_data import MaskedCollator, masked_loss, MASK_VERSION

WEIGHT = 0.05
ACCUMULATION = 8


def schedule(seed, size=48, count=400):
    rng = random.Random(seed + 19317)
    result = []
    while len(result) < count:
        order = list(range(size))
        rng.shuffle(order)
        result.extend(order)
    return result[:count]


def attach(trainer, features, audits, seed, route, output, run_id, count=400):
    assert len(features) == len(audits)
    trainer.anchor_features = features
    trainer.anchor_audits = audits
    trainer.anchor_schedule = schedule(seed, len(features), count)
    trainer.anchor_collator = MaskedCollator(trainer.processing_class.pad_token_id)
    trainer.anchor_route = route
    trainer.anchor_output = Path(output)
    trainer.anchor_run_id = run_id
    trainer.anchor_last_step = None
    trainer.anchor_slot = 0
    trainer.model_accepts_loss_kwargs = False


def add_loss(trainer, model, grpo_loss=None, scheduled_index=None):
    import torch
    step = trainer.state.global_step
    if trainer.anchor_last_step != step:
        if trainer.anchor_last_step is not None and trainer.anchor_slot != ACCUMULATION:
            raise RuntimeError('Incomplete replay microbatches before optimizer update')
        trainer.anchor_last_step, trainer.anchor_slot = step, 0
    slot = trainer.anchor_slot
    if slot >= ACCUMULATION:
        raise RuntimeError('More than eight replay microbatches in one optimizer step')
    position = step * ACCUMULATION + slot
    if position >= len(trainer.anchor_schedule):
        raise RuntimeError('Replay exceeds frozen schedule')
    if scheduled_index is not None and scheduled_index != position:
        raise RuntimeError('Supervision-only dataloader/resume schedule differs')
    index = trainer.anchor_schedule[position]
    batch = trainer.anchor_collator([trainer.anchor_features[index]])
    batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items()}
    labels = batch.pop('labels')
    # Prompt and repair-code tokens remain -100 in labels. Mean over active
    # target tokens per example; the Trainer performs accumulation scaling once.
    outputs = model(**batch)
    ce = masked_loss(outputs.logits, labels)
    weighted = WEIGHT * ce
    total = weighted if grpo_loss is None else grpo_loss + weighted
    if not bool(torch.isfinite(total)):
        raise RuntimeError('Nonfinite combined replay loss')
    audit = trainer.anchor_audits[index]
    event = {'event': 'assertion_replay_loss', 'run_id': trainer.anchor_run_id,
             'route': trainer.anchor_route, 'optimizer_step': step, 'microbatch_slot': slot,
             'schedule_position': position, 'training_case_id': audit['case_id'],
             'feature_index': index, 'input_ids_sha256': audit['input_ids_sha256'],
             'labels_sha256': audit['labels_sha256'], 'mask_version': MASK_VERSION,
             'prompt_target_tokens': 0, 'repair_code_target_tokens': 0,
             'active_target_tokens': int((labels[:, 1:] != -100).sum()),
             'coefficient': WEIGHT, 'cross_entropy': float(ce.detach()),
             'weighted_supervision_loss': float(weighted.detach()),
             'grpo_loss': None if grpo_loss is None else float(grpo_loss.detach()),
             'total_loss': float(total.detach()), 'finite': True}
    with (trainer.anchor_output / 'replay_audit.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, allow_nan=False) + '\n')
    trainer.anchor_slot += 1
    return total


def hybrid_class():
    from aprkit.grpo_monitor import monitored_trainer_class
    class Hybrid(monitored_trainer_class()):
        def _compute_loss(self, model, inputs):
            grpo = super()._compute_loss(model, inputs)
            return add_loss(self, model, grpo_loss=grpo)
    return Hybrid


def supervision_class():
    from transformers import Trainer
    from torch.utils.data import SequentialSampler
    class ReplayOnly(Trainer):
        def _get_train_sampler(self):
            return SequentialSampler(self.train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if return_outputs:
                raise ValueError('No supervised evaluation inside optimizer loop')
            position = int(inputs['schedule_position'][0])
            return add_loss(self, model, scheduled_index=position)
    return ReplayOnly


def schedule_collator(features):
    import torch
    return {'schedule_position': torch.tensor([v['schedule_position'] for v in features], dtype=torch.long)}
