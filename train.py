"""Portable entry point around the completed experiment's training components.

Cloud launch/recovery bindings and private checkpoint seals are deliberately
outside this source release. No training occurs when --dry-run is supplied.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import uuid

from aprkit.common import file_sha256, write_json
from dataset_io import load_tasks


def read_settings(path, seed):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    route = config['route']
    if route not in ('sft30', 'grpo4', 'grpo8', 'hybrid', 'supervision_only'):
        raise ValueError('Unsupported training route')
    config['training']['seed'] = seed
    if config['lora']['r'] != 16 or config['expected_training_tasks'] != 48:
        raise ValueError('Published protocol uses one rank16 actor and 48 tasks')
    expected_steps = 30 if route == 'sft30' else 50
    if config['training']['max_steps'] != expected_steps:
        raise ValueError('Fixed endpoint differs')
    if route in ('grpo4', 'grpo8', 'hybrid'):
        n = 4 if route == 'grpo4' else 8
        if config['training']['num_generations'] != n or config['training']['gradient_accumulation_steps'] != n:
            raise ValueError('Group size and accumulation differ from the published protocol')
        if config['training']['use_vllm'] or config['training']['loss_type'] != 'bnpo':
            raise ValueError('Expected native BNPO training')
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/grpo8.json')
    parser.add_argument('--seed', type=int, choices=[46, 47, 48], default=46)
    parser.add_argument('--base-model', help='Local original base model directory')
    parser.add_argument('--initial-adapter', help='Local rank16 starting adapter; SFT30 for GRPO/replay')
    parser.add_argument('--train-file', help='Caller-supplied training JSONL; see data/README.md')
    parser.add_argument('--output-dir')
    parser.add_argument('--dry-run', action='store_true', help='Validate config only; no GPU/model/code execution')
    args = parser.parse_args()
    config = read_settings(args.config, args.seed)
    if args.dry_run:
        print(json.dumps({'config_valid': True, 'route': config['route'], 'seed': args.seed,
                          'optimizer_steps': config['training']['max_steps'],
                          'training_started': False, 'data_or_model_validated': False}))
        return
    for name in ('base_model', 'initial_adapter', 'train_file', 'output_dir'):
        if not getattr(args, name):
            parser.error('--' + name.replace('_', '-') + ' is required outside --dry-run')
    for package, wanted in [('trl', '0.18.2'), ('peft', '0.15.2'), ('transformers', '4.51.3')]:
        if importlib.metadata.version(package) != wanted:
            raise RuntimeError('Install the pinned training dependencies: ' + package)
    route = config['route']
    online = route in ('grpo4', 'grpo8', 'hybrid')
    supervised = route in ('sft30', 'hybrid', 'supervision_only')
    rows = load_tasks(args.train_file, expected_size=48, supervised=supervised)
    if online and any(not isinstance(r.get('gold_tests'), list) or not r['gold_tests'] for r in rows):
        raise ValueError('GRPO token preflight requires gold_tests; these never enter policy prompts')
    config.update(model_path=str(Path(args.base_model).resolve()), initial_adapter=str(Path(args.initial_adapter).resolve()),
                  train_file=str(Path(args.train_file).resolve()), dev_file=str(Path(args.train_file).resolve()),
                  output_dir=str(Path(args.output_dir).resolve()))
    from aprkit.training import require_gpu, prepare_run, budget_grpo, trainer_args, enable_cached_generation, make_callback, finish
    from aprkit.development import actor_fingerprint, check_actor, install_fixed_sft_reference, actor_guard_callback
    from aprkit.grpo_monitor import guard_callback, monitored_trainer_class
    from modeling import load_actor
    from peft import get_peft_model_state_dict
    from transformers import set_seed, TrainingArguments
    from trl import GRPOConfig
    from datasets import Dataset
    torch = require_gpu()
    torch.set_num_threads(4)
    set_seed(args.seed)
    manifest = prepare_run(config, route)
    manifest['initial_adapter_sha256'] = file_sha256(Path(config['initial_adapter']) / 'adapter_model.safetensors')
    write_json(Path(config['output_dir']) / 'run_manifest.json', manifest)
    model, tokenizer = load_actor(config)
    model.enable_input_require_grads()
    initial = actor_fingerprint(get_peft_model_state_dict(model))
    verify_reference = None if route == 'sft30' else install_fixed_sft_reference(model, config['initial_adapter'])
    model.to('cuda:0')
    run_id, out = uuid.uuid4().hex, Path(config['output_dir'])
    callbacks = [actor_guard_callback(), guard_callback(out / 'numerical_audit.jsonl', run_id), make_callback(manifest)]
    features, audits = [], []
    if supervised:
        from masked_data import encode
        for row in rows:
            feature, audit = encode(row, tokenizer, 1536)
            features.append(feature)
            audits.append(audit)
        write_json(out / 'mask_audit.json', audits)
    settings = dict(config['training'])
    settings.pop('max_length', None)
    if online:
        from gated_reward import GateReward
        from aprkit.execution import Executor
        from anchor_loss import hybrid_class
        tokenizer.padding_side = 'left'
        enable_cached_generation(model)
        train, skipped = budget_grpo(rows, tokenizer, settings['max_prompt_length'], settings['max_completion_length'])
        if skipped or len(train) != len(rows):
            raise ValueError('Training token budget differs; no silent truncation or dropped tasks')
        cls = hybrid_class() if route == 'hybrid' else monitored_trainer_class()
        trainer = cls(model=model, processing_class=tokenizer,
                      args=GRPOConfig(output_dir=str(out), **settings), train_dataset=Dataset.from_list(train),
                      reward_funcs=[GateReward(Executor(**config['execution']), out / 'candidates.jsonl', run_id,
                                               num_generations=settings['num_generations'])], callbacks=callbacks)
        if trainer.ref_model is not None:
            raise RuntimeError('Expected the shared-base frozen SFT reference')
        trainer._audit_path, trainer._audit_run_id = out / 'numerical_audit.jsonl', run_id
    else:
        tokenizer.padding_side = 'right'
        if route == 'sft30':
            from supervised_trainer import make_trainer_class
            from masked_data import MaskedCollator
            trainer = make_trainer_class()(model=model, processing_class=tokenizer,
                args=TrainingArguments(output_dir=str(out), **settings), train_dataset=Dataset.from_list(features),
                data_collator=MaskedCollator(tokenizer.pad_token_id), callbacks=callbacks)
            trainer.model_accepts_loss_kwargs = False
            trainer.audit_path, trainer.run_id = out / 'loss_audit.jsonl', run_id
        else:
            from anchor_loss import supervision_class, schedule_collator
            def forbid_generation(*unused, **unused_kwargs):
                raise RuntimeError('Supervision-only control cannot generate online candidates')
            model.generate = forbid_generation
            trainer = supervision_class()(model=model, processing_class=tokenizer,
                args=TrainingArguments(output_dir=str(out), **settings),
                train_dataset=Dataset.from_list([{'schedule_position': i} for i in range(400)]),
                data_collator=schedule_collator, callbacks=callbacks)
    if route in ('hybrid', 'supervision_only'):
        from anchor_loss import attach
        attach(trainer, features, audits, args.seed, route, out, run_id)
    torch.cuda.reset_peak_memory_stats()
    metrics = trainer.train().metrics
    state = get_peft_model_state_dict(model)
    if trainer.state.global_step != config['training']['max_steps'] or not all(bool(torch.isfinite(v).all()) for v in state.values()):
        raise RuntimeError('Incomplete or nonfinite final actor')
    if verify_reference:
        reference_audit = verify_reference()
        if bool(reference_audit['reference_context_calls']) != online:
            raise RuntimeError('Unexpected fixed-reference use')
    else:
        reference_audit = None
    check_actor(model)
    finish(trainer, tokenizer, manifest, {'train_metrics':metrics,'actor_updated':actor_fingerprint(state)!=initial,
           'fixed_reference':reference_audit,'route':route,'public_portable_entrypoint':True})


if __name__ == '__main__':
    main()
