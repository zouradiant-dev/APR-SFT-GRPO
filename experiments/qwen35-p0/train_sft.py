"""Train the Qwen3.5-2B LoRA SFT starting adapter on external APR JSONL."""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time

from train_p0 import QWEN35_REPO, QWEN35_REVISION, paired_prompt, resolve_aprkit_root, resolve_base_model


PROMPT_PROTOCOL = 'two-required-blocks-v2'
MAX_SEQUENCE = 2048
MICRO_BATCH = 2
ACCUMULATE = 4
EPOCHS = 1
LR = 1e-4
WARMUP = 10
RANK = 16
ALPHA = 32
DROPOUT = 0.05
LINEAR_TARGETS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
CHECKPOINT_FILES = (*ADAPTER_FILES, 'trainer_state.json', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def examples_from(path):
    from aprkit.common import read_jsonl
    from aprkit.task import completion, normalize, parse_answer

    examples, case_ids = [], set()
    for source in read_jsonl(path):
        row = normalize(source)
        case_id, name = row['case_id'], row['id']
        require(case_id not in case_ids, f'Duplicate training case: {name}')
        require(source.get('case_id', case_id) == case_id, f'Incorrect case_id: {name}')
        tests = row.get('supervised_tests')
        require(isinstance(tests, list) and len(tests) == 3, f'Expected three supervised assertions: {name}')
        target = completion(tests, row['ground_truth'])
        parsed = parse_answer(target, row['entry_point'])
        require(parsed['valid'] and len(parsed['tests']) == 3, f'Invalid supervised output: {name}')
        examples.append((row, target))
        case_ids.add(case_id)
    require(examples, 'The training file must contain at least one example.')
    return examples


def tokenize_training(examples, tokenizer):
    from aprkit.task import prompt

    terminal = tokenizer.convert_tokens_to_ids('<|im_end|>')
    require(isinstance(terminal, int) and tokenizer.convert_ids_to_tokens(terminal) == '<|im_end|>',
            'Missing Qwen assistant end token.')
    encoded, prompt_lengths, target_lengths = [], [], []
    for row, target in examples:
        rendered = tokenizer.apply_chat_template(paired_prompt(row, prompt), tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
        marker = '<|im_start|>assistant\n'
        assistant_prefix = rendered.rsplit(marker, 1)[-1].strip()
        require(marker in rendered and assistant_prefix in ('', '<think>\n\n</think>'),
                'Qwen3.5 non-thinking assistant prefix not recognized.')
        prefix = tokenizer(rendered, add_special_tokens=False)['input_ids']
        answer = tokenizer(target, add_special_tokens=False)['input_ids']
        require(prefix and answer and terminal not in answer, f'Invalid assistant tokens: {row["id"]}')
        answer = answer + [terminal]
        full = prefix + answer
        require(len(full) <= MAX_SEQUENCE, f'{row["id"]} needs {len(full)} tokens. No truncation was applied.')
        encoded.append({'input_ids': full, 'labels': [-100] * len(prefix) + answer})
        prompt_lengths.append(len(prefix))
        target_lengths.append(len(answer))
    audit = dict(rows=len(encoded), max_input_with_target=max(len(item['input_ids']) for item in encoded),
                 max_prompt=max(prompt_lengths), max_target_with_eos=max(target_lengths),
                 median_target_with_eos=statistics.median(target_lengths), trained_tokens=sum(target_lengths))
    return encoded, audit


def collator(pad, torch):
    def batch(rows):
        size = (max(len(row['input_ids']) for row in rows) + 7) // 8 * 8
        inputs, attention, labels = [], [], []
        for row in rows:
            length = len(row['input_ids'])
            missing = size - length
            inputs.append(row['input_ids'] + [pad] * missing)
            attention.append([1] * length + [0] * missing)
            labels.append(row['labels'] + [-100] * missing)
        return {
            'input_ids': torch.tensor(inputs, dtype=torch.long),
            'attention_mask': torch.tensor(attention, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
        }
    return batch


def find_targets(model, torch):
    names = sorted(name for name, module in model.named_modules()
                   if name.startswith('model.language_model.layers.')
                   and name.rsplit('.', 1)[-1] in LINEAR_TARGETS and isinstance(module, torch.nn.Linear))
    require({name.rsplit('.', 1)[-1] for name in names} == LINEAR_TARGETS,
            'Expected Qwen3.5 text layers were not found.')
    return names


def latest_checkpoint(folder):
    checkpoints = [path for path in folder.glob('checkpoint-*')
                   if path.is_dir() and path.name[11:].isdigit()
                   and all((path / filename).is_file() for filename in CHECKPOINT_FILES)]
    return max(checkpoints, key=lambda path: int(path.name[11:]), default=None)


def adapter_hash(directory):
    from aprkit.common import file_sha256

    return {name: file_sha256(directory / name) for name in ADAPTER_FILES}


def verify_saved_weights(directory, torch):
    from safetensors import safe_open

    with safe_open(directory / 'adapter_model.safetensors', framework='pt', device='cpu') as weights:
        keys = list(weights.keys())
        require(keys and all('.lora_A.' in key or '.lora_B.' in key for key in keys), 'Expected only LoRA weights.')
        updated = False
        for key in keys:
            tensor = weights.get_tensor(key)
            require(torch.isfinite(tensor).all().item(), f'Non-finite saved adapter tensor: {key}')
            if '.lora_B.' in key and torch.count_nonzero(tensor).item():
                updated = True
        require(updated, 'LoRA B weights were not updated.')


def settings(seed):
    return dict(seed=seed, epochs=EPOCHS, micro_batch=MICRO_BATCH, accumulate=ACCUMULATE,
                learning_rate=LR, warmup_steps=WARMUP, scheduler='cosine', max_sequence=MAX_SEQUENCE,
                prompt_protocol=PROMPT_PROTOCOL, lora=dict(rank=RANK, alpha=ALPHA, dropout=DROPOUT))


def train(args, examples, config):
    import torch
    from aprkit.common import file_sha256, write_json
    from filelock import FileLock
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (AutoTokenizer, Qwen3_5ForConditionalGeneration, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'Expected a single BF16 CUDA GPU.')
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / 'checkpoints'
    plan_file = output / 'training_plan.json'
    summary_file = output / 'training_summary.json'
    final = output / 'final_adapter'

    class FiniteTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            loss = result[0] if return_outputs else result
            require(torch.isfinite(loss.detach()).all().item(), 'Non-finite training loss.')
            return result

    class AuditCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for name in ('loss', 'grad_norm', 'train_loss'):
                if logs and name in logs:
                    require(math.isfinite(float(logs[name])), f'Non-finite {name} at step {state.global_step}.')

    with FileLock(output / '.training.lock', timeout=0):
        set_seed(args.seed)
        base = resolve_base_model(args.base_model, 'qwen35')
        revision = QWEN35_REVISION if args.base_model is None else None
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        data, token_audit = tokenize_training(examples, tokenizer)
        steps = math.ceil(math.ceil(len(examples) / MICRO_BATCH) / ACCUMULATE) * EPOCHS
        plan = dict(config, model=QWEN35_REPO, revision=revision, base_directory=str(base),
                    model_config_sha256=file_sha256(base / 'config.json'),
                    train_sha256=file_sha256(args.train_file), rows=len(examples), expected_steps=steps,
                    package_versions={name: importlib.metadata.version(name)
                                      for name in ('torch', 'transformers', 'accelerate', 'peft')})
        if plan_file.is_file():
            require(json.loads(plan_file.read_text(encoding='utf-8')) == plan,
                    'Existing run has different inputs or settings.')
        else:
            require(not any(path.exists() for path in (checkpoint_dir, final, summary_file)),
                    'Existing training outputs are missing their run plan.')
            write_json(plan_file, plan)
        if final.is_dir():
            complete_path = final / 'training_summary.json'
            require(complete_path.is_file(), 'Final adapter is missing its training summary.')
            result = json.loads(complete_path.read_text(encoding='utf-8'))
            require(result['complete'] and result['plan'] == plan and result['adapter_files'] == adapter_hash(final),
                    'Final adapter or training provenance changed.')
            write_json(summary_file, result)
            print(f'Existing verified adapter: {final}', flush=True)
            return
        print('TOKEN AUDIT:', json.dumps(token_audit), flush=True)
        write_json(output / 'token_audit.json', token_audit)

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True, use_safetensors=True)
        targets = find_targets(model, torch)
        model.config.use_cache = False
        model.config.get_text_config().use_cache = False
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=RANK, lora_alpha=ALPHA,
                                              lora_dropout=DROPOUT, bias='none', target_modules=targets,
                                              revision=revision))
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        require(len(trainable) == 2 * len(targets)
                and all('.language_model.' in name and '.lora_' in name for name in trainable),
                'Trainable parameters include unexpected modules.')
        adapter_parameters, all_parameters = model.get_nb_trainable_parameters()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        require(tokenizer.pad_token_id is not None, 'Tokenizer pad token is unavailable.')
        arguments = TrainingArguments(
            output_dir=str(checkpoint_dir), per_device_train_batch_size=MICRO_BATCH,
            gradient_accumulation_steps=ACCUMULATE, num_train_epochs=EPOCHS, learning_rate=LR,
            warmup_steps=WARMUP, lr_scheduler_type='cosine', optim='adamw_torch', max_grad_norm=1.0,
            weight_decay=0.0, bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False}, logging_steps=10, logging_first_step=True,
            logging_nan_inf_filter=False, save_steps=50, save_total_limit=2, report_to='none',
            remove_unused_columns=False, dataloader_drop_last=False, seed=args.seed, data_seed=args.seed)
        trainer = FiniteTrainer(model=model, args=arguments, train_dataset=data,
                                data_collator=collator(tokenizer.pad_token_id, torch), callbacks=[AuditCallback()])
        checkpoint = latest_checkpoint(checkpoint_dir)
        print(f'TRAIN: {len(examples)} rows | {steps} optimizer steps | {adapter_parameters:,} adapter params '
              f'| resume={checkpoint}', flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint is not None else None)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        require(result.global_step == steps and trainer.state.epoch is not None and trainer.state.epoch >= EPOCHS - 0.001,
                f'Training ended before the configured epoch: {result.global_step} / {steps} steps.')

        with tempfile.TemporaryDirectory(prefix='.sft-', dir=output) as temporary:
            staged = Path(temporary) / 'adapter'
            model.save_pretrained(staged, safe_serialization=True)
            verify_saved_weights(staged, torch)
            summary = dict(complete=True, plan=plan, global_step=result.global_step,
                           epoch=trainer.state.epoch, train_loss=result.training_loss, train_metrics=result.metrics,
                           lora_targets=targets, trainable_parameters=adapter_parameters,
                           all_parameters=all_parameters, wall_seconds=elapsed, adapter_files=adapter_hash(staged),
                           peak_allocated_mib=torch.cuda.max_memory_allocated() / (1024 * 1024),
                           peak_reserved_mib=torch.cuda.max_memory_reserved() / (1024 * 1024))
            write_json(staged / 'training_summary.json', summary)
            staged.rename(final)
        write_json(summary_file, summary)
        print(f'TRAIN COMPLETE: {final}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-file', type=Path, help='External normalized APR JSONL with three supervised tests per row')
    parser.add_argument('--output-dir', type=Path, help='Directory for checkpoints and final_adapter')
    parser.add_argument('--base-model', type=Path, help='Local Qwen3.5-2B directory, or use the pinned HF revision')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true', help='Check configuration and any supplied JSONL without GPU')
    args = parser.parse_args(argv)
    if not args.dry_run and (args.train_file is None or args.output_dir is None):
        parser.error('--train-file and --output-dir are required unless --dry-run is set')
    sys.path.insert(0, str(resolve_aprkit_root(None)))
    if args.train_file is not None:
        args.train_file = args.train_file.expanduser().resolve()
    examples = examples_from(args.train_file) if args.train_file is not None else None
    config = settings(args.seed)
    if args.dry_run:
        model_path = args.base_model
        print(json.dumps(dict(config, dry_run=True, rows=len(examples) if examples is not None else None,
                              model=QWEN35_REPO, revision=QWEN35_REVISION if model_path is None else None,
                              local_base_model=model_path is not None), indent=2))
        return 0
    train(args, examples, config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
