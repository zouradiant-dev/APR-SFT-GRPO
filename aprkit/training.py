"""Portable subset of the historical training helpers; model imports stay lazy."""
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
from .common import digest, file_sha256, write_json

def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run this stage on a CUDA GPU machine.')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('This pilot requires exactly one visible GPU; set CUDA_VISIBLE_DEVICES=0.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is unavailable on the visible GPU.')
    return torch


def model_signature(path):
    path = Path(path).resolve()
    if not (path / 'config.json').exists() or not list(path.glob('*.safetensors')):
        raise RuntimeError('Expected a local complete safetensors model: ' + str(path))
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in ('.json', '.safetensors', '.model', '.txt'))
    return {'path': str(path), 'files': {p.name: file_sha256(p) for p in files}}


def environment():
    import torch
    versions = {}
    for name in ('torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets', 'numpy'):
        versions[name] = importlib.metadata.version(name)
    return {'versions': versions, 'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def prepare_run(config, phase, resume=None):
    output = Path(config['output_dir'])
    signature = model_signature(config['model_path'])
    manifest = {
        'phase': phase, 'config': config, 'base_signature': signature,
        'base_fingerprint': digest(signature['files']),
        'data_hashes': {key: file_sha256(config[key]) for key in ('train_file', 'dev_file')},
        'environment': environment(), 'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    if resume:
        resume = Path(resume).resolve()
        if not (resume / 'trainer_state.json').exists():
            raise RuntimeError('Resume requires a trainer checkpoint, not an exported model or adapter directory.')
        previous = json.loads((resume / 'run_manifest.json').read_text(encoding='utf-8'))
        if previous['phase'] != phase or previous['base_fingerprint'] != manifest['base_fingerprint']:
            raise RuntimeError('Resume checkpoint phase or frozen base model does not match.')
        if previous['config']['lora'] != config['lora']:
            raise RuntimeError('Resume LoRA configuration differs.')
        if previous.get('data_hashes') != manifest['data_hashes']:
            raise RuntimeError('Resume dataset contents differ.')
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'resume_manifest.json', {'checkpoint': str(resume), **manifest})
    else:
        if output.exists() and any(output.iterdir()):
            raise RuntimeError('Output is not empty. Choose --output-dir for a new run, or explicitly --resume a checkpoint.')
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'run_manifest.json', manifest)
    return manifest


def budget_grpo(rows, tokenizer, prompt_limit, completion_limit):
    from .task import completion, prompt
    kept, skipped = [], []
    for row in rows:
        messages = prompt(row)
        p = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        c = len(tokenizer(completion(row['gold_tests'], row['ground_truth']), add_special_tokens=False)['input_ids'])
        # Use known targets only to audit the pilot budget, never as model inputs.
        if p <= prompt_limit and c + 1 <= completion_limit:
            kept.append({**row, 'prompt': messages})
        else:
            skipped.append({'case_id': row['case_id'], 'prompt_tokens': p, 'target_tokens': c})
    if len(kept) < 2:
        raise RuntimeError('Too few complete GRPO pilot examples fit the token budget.')
    return kept, skipped


def trainer_args(config, cls):
    from dataclasses import fields
    allowed = {item.name for item in fields(cls)}
    values = {**config['training'], 'output_dir': config['output_dir']}
    unknown = set(values) - allowed
    if unknown:
        raise RuntimeError('Unsupported trainer fields for installed version: ' + str(sorted(unknown)))
    return cls(**values)


def enable_cached_generation(model):
    """Use eval mode only while generating; restore train mode before GRPO loss."""
    original = model.generate
    audit = {'calls': 0, 'uses_eval_mode': True, 'uses_kv_cache': True}

    def cached_generate(*args, **kwargs):
        was_training = model.training
        try:
            model.eval()
            kwargs['use_cache'] = True
            audit['calls'] += 1
            return original(*args, **kwargs)
        finally:
            model.train(was_training)

    model.generate = cached_generate
    return audit


def make_callback(manifest):
    from transformers import TrainerCallback

    class AuditCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            write_json(Path(args.output_dir) / ('checkpoint-' + str(state.global_step)) / 'run_manifest.json', manifest)

        def on_log(self, args, state, control, logs=None, **kwargs):
            with (Path(args.output_dir) / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'step': state.global_step, **(logs or {})}) + '\n')

    return AuditCallback()


def finish(trainer, tokenizer, manifest, statistics):
    import torch
    adapter = Path(trainer.args.output_dir) / 'adapter'
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    write_json(adapter / 'run_manifest.json', manifest)
    trainer.save_state()
    statistics.update({
        'global_step': trainer.state.global_step,
        'max_memory_allocated_bytes': torch.cuda.max_memory_allocated(),
        'max_memory_reserved_bytes': torch.cuda.max_memory_reserved(),
        'adapter_has_nonzero_delta': any(bool((p.detach().abs() > 0).any()) for name, p in trainer.model.named_parameters() if 'lora_B' in name),
    })
    write_json(Path(trainer.args.output_dir) / 'summary.json', statistics)
    print(json.dumps({'adapter': str(adapter), **statistics}, ensure_ascii=False), flush=True)
