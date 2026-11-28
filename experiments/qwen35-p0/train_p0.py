"""P0-1 v2 single-GPU training entry point: Centered Span-Decoupled RL + SCEG-Aware Differential Input Reward.

Key v2 upgrades:
- Zero-mean centered per-assertion local credit (skips truly flat groups; zero uncentered KL drift).
- `sceg_aware` reward mode (default): rewards patch correctness (`base_pass`) on Python tokens
  and both exact counterexamples & bug-differentiating inputs on JSON assertion tokens.
- `seq_mean` token normalization + `lr=1e-5` default (restores full effective step size on patches
  without standard-GRPO std-division noise explosion).
- Single-base dual-LoRA KL reference + gradient checkpointing + chunked CE (~6.1 GB VRAM on 24GB GPU).
- Periodic checkpoint saving (`--checkpoint-every 48`) so 192-group runs save `g48/g96/g144/g192` adapters.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import copytree
import sys
import tempfile
from typing import Any

from bounded_trace import (
    DEFAULT_MAX_TRACE_TOKENS,
    TRACE_PROTOCOL,
    build_traced_prompt,
    evaluate_traced_candidate,
)
from span_credit import (
    build_group_token_weights,
    byte_token_bounds,
    decoupled_rewards,
    differential_input_flags,
    dr_grpo_loss_terms,
)

ACTOR_ADAPTER = 'default'
REF_ADAPTER = 'frozen_sft'
QWEN35_REPO = 'Qwen/Qwen3.5-2B'
QWEN35_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'

FORMAT_REMINDER = '''

Return both fenced blocks IN THE SAME REPLY. The answer ends after the second block.
Use this layout, replacing the placeholders with your own assertions and complete fix:
```json
["assert {entry}(...) == EXPECTED"]
```
```python
# Complete corrected Python implementation, including any imports and helpers.
```
The JSON array must contain 1 to 3 strings that each start with `assert ` and call `{entry}`.
Use valid JSON double quotes for the array items and single quotes for Python string literals inside them.
Start directly with the JSON fence. Include the Python block even if unsure of an assertion.'''


def paired_prompt(row: dict[str, Any], base_prompt_fn: Any) -> list[dict[str, str]]:
    """Exact `two-required-blocks-v2` prompt used by Qwen3.5 SFT and GRPO."""
    message = base_prompt_fn(row)[0]
    return [dict(message, content=message['content'] + FORMAT_REMINDER.format(entry=row['entry_point']))]


def resolve_stop_tokens(configured: Any, tokenizer: Any) -> list[int]:
    """Include both model eos_token_id and Qwen `<|im_end|>` turn stop token."""
    ids = {configured} if isinstance(configured, int) else set(configured or ())
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    turn_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if isinstance(turn_end, int) and tokenizer.convert_ids_to_tokens(turn_end) == '<|im_end|>':
        ids.add(turn_end)
    return sorted(i for i in ids if isinstance(i, int))


def resolve_base_model(explicit: Path | None, model_tag: str) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    if model_tag == 'qwen35':
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        download_kwargs = dict(
            repo_id=QWEN35_REPO,
            revision=QWEN35_REVISION,
            max_workers=3,
            allow_patterns=['*.json', '*.txt', '*.jinja', '*.model', '*.safetensors'],
        )
        try:
            return Path(snapshot_download(**download_kwargs, local_files_only=True))
        except LocalEntryNotFoundError:
            print(f'Local cache missing; downloading {QWEN35_REPO}@{QWEN35_REVISION} ...', flush=True)
            return Path(snapshot_download(**download_kwargs, local_files_only=False))
    raise RuntimeError('--base-model is required when --model-tag is not qwen35')


def resolve_aprkit_root(explicit: Path | None) -> Path:
    configured = explicit or os.environ.get('APR_SFT_PACKAGE')
    root = (
        Path(configured).expanduser().resolve()
        if configured
        else Path(__file__).resolve().parents[2]
    )
    if not (root / 'aprkit' / 'execution.py').is_file():
        raise RuntimeError(f'Cannot locate aprkit at {root}. Pass --sft-package explicitly.')
    return root


def select_tasks(
    rows: list[dict[str, Any]],
    cases_from: Path | None,
    max_tasks: int,
    seed: int,
    *,
    min_prefix_cases: int = 0,
) -> list[dict[str, Any]]:
    """Select distinct-parent-first training tasks with order-invariant shuffling.

    Shuffles the full `rows` list BEFORE filtering `seen_cases` so extending from a
    48-case prefix vs. a 192-case prefix yields the EXACT same 349 `case_id` sequence.
    """
    import random

    lookup = {r['case_id']: r for r in rows}
    chosen: list[dict[str, Any]] = []
    seen_cases: set[str] = set()
    seen_parents: set[tuple[str, str]] = set()

    if cases_from is not None:
        cases_path = cases_from.expanduser().resolve()
        payload = json.loads(cases_path.read_text(encoding='utf-8'))
        case_ids = payload.get('selected_cases') or payload.get('cases') or payload.get('training_ids')
        if not isinstance(case_ids, list) or not case_ids:
            raise RuntimeError(f'No selected_cases/cases/training_ids list found in {cases_path}')
        if min_prefix_cases > 0:
            if len(case_ids) < min_prefix_cases:
                raise RuntimeError(
                    f'--skip-tasks={min_prefix_cases} exceeds prefix length {len(case_ids)} in {cases_path}; '
                    'refusing to silently skip untrained tasks.'
                )
            summary_sibling = cases_path.parent / 'training_summary.json'
            if cases_path.name == 'plan.json' and summary_sibling.is_file():
                summary_data = json.loads(summary_sibling.read_text(encoding='utf-8'))
                if not summary_data.get('complete'):
                    raise RuntimeError(f'Parent run at {cases_path.parent} is not marked complete.')
        for cid in case_ids:
            if cid not in lookup:
                raise RuntimeError(f'case_id {cid} from {cases_path} not found in train file')
            row = lookup[cid]
            chosen.append(row)
            seen_cases.add(cid)
            seen_parents.add((row['dataset'], str(row['id'])))
            if len(chosen) >= max_tasks:
                return chosen

    if len(chosen) < max_tasks:
        rng = random.Random(seed + 9001)
        shuffled_all = list(rows)
        rng.shuffle(shuffled_all)
        # First pass: maximize distinct parent tasks in deterministic global order
        for row in shuffled_all:
            if row['case_id'] in seen_cases:
                continue
            parent = (row['dataset'], str(row['id']))
            if parent not in seen_parents:
                chosen.append(row)
                seen_cases.add(row['case_id'])
                seen_parents.add(parent)
                if len(chosen) >= max_tasks:
                    return chosen
        # Second pass if max_tasks exceeds distinct parent count
        for row in shuffled_all:
            if row['case_id'] not in seen_cases:
                chosen.append(row)
                seen_cases.add(row['case_id'])
                if len(chosen) >= max_tasks:
                    return chosen

    return chosen[:max_tasks]


def disable_model_dropout(model: Any) -> int:
    """Zero out dropout modules (e.g. LoRA dropout=0.05) so rollout & policy logprobs match exactly."""
    disabled = 0
    for module in model.modules():
        if hasattr(module, 'p') and isinstance(getattr(module, 'p'), float) and module.p > 0.0:
            module.p = 0.0
            disabled += 1
    return disabled


def install_shared_base_reference(model: Any, ref_adapter_dir: Path, torch: Any):
    """Load frozen SFT reference adapter onto the SAME base model (zero extra base VRAM)."""
    from peft import get_peft_model_state_dict

    if REF_ADAPTER in model.peft_config:
        raise ValueError(f'Reference adapter {REF_ADAPTER!r} already loaded')
    model.load_adapter(str(ref_adapter_dir), adapter_name=REF_ADAPTER, is_trainable=False)
    model.set_adapter(ACTOR_ADAPTER)
    for name, param in model.named_parameters():
        param.requires_grad_('lora_' in name and f'.{ACTOR_ADAPTER}.' in name)
    frozen_snapshot = {
        k: v.detach().cpu().clone()
        for k, v in get_peft_model_state_dict(model, adapter_name=REF_ADAPTER).items()
    }

    @contextmanager
    def reference_context():
        if model.active_adapter != ACTOR_ADAPTER:
            raise RuntimeError(f'Expected active adapter {ACTOR_ADAPTER!r}, got {model.active_adapter!r}')
        grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
        try:
            model.set_adapter(REF_ADAPTER)
            for p in model.parameters():
                p.requires_grad_(False)
            yield
        finally:
            model.set_adapter(ACTOR_ADAPTER)
            for name, p in model.named_parameters():
                p.requires_grad_(grad_flags[name])

    def verify_unchanged() -> bool:
        current = get_peft_model_state_dict(model, adapter_name=REF_ADAPTER)
        if set(current) != set(frozen_snapshot):
            raise RuntimeError('Frozen reference adapter keys changed')
        for k, v in current.items():
            if not torch.equal(v.detach().cpu(), frozen_snapshot[k]):
                raise RuntimeError(f'Frozen reference weight drifted: {k}')
        return True

    verify_unchanged()
    return reference_context, verify_unchanged


def compute_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    width: int,
    temperature: float,
    torch: Any,
    chunk_size: int = 128,
):
    """Compute per-token log-probs via chunked cross-entropy (low peak VRAM on 248k vocab)."""
    import torch.nn.functional as F

    positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0).expand_as(input_ids)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=positions,
        use_cache=False,
        logits_to_keep=width + 1,
    )
    logits = out.logits[:, :-1]
    targets = input_ids[:, -width:]
    chunks = []
    for start in range(0, width, chunk_size):
        end = min(width, start + chunk_size)
        sub_logits = logits[:, start:end].float() / temperature
        sub_targets = targets[:, start:end]
        nll = F.cross_entropy(
            sub_logits.reshape(-1, sub_logits.size(-1)),
            sub_targets.reshape(-1),
            reduction='none',
        ).view_as(sub_targets)
        chunks.append(-nll)
    return torch.cat(chunks, dim=1)


def pad_group(prompt_ids: list[int], completions: list[list[int]], weights: list[list[float]], pad_id: int):
    width = max(len(c) for c in completions)
    ids, mask, keep, w_rows = [], [], [], []
    for tokens, w in zip(completions, weights, strict=True):
        extra = width - len(tokens)
        ids.append(prompt_ids + tokens + [pad_id] * extra)
        mask.append([1] * (len(prompt_ids) + len(tokens)) + [0] * extra)
        keep.append([True] * len(tokens) + [False] * extra)
        w_rows.append(w + [0.0] * extra)
    return ids, mask, keep, w_rows


def dr_grpo_step(
    model: Any,
    ref_context: Any,
    optimizer: Any,
    params: list[Any],
    prompt_ids: list[int],
    completions: list[list[int]],
    token_weights: list[list[float]],
    pad_id: int,
    *,
    temperature: float,
    beta: float,
    max_completion_tokens: int,
    loss_norm: str,
    microbatch: int,
    torch: Any,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    all_kl = []
    n_samples = len(completions)

    for offset in range(0, n_samples, microbatch):
        sub_ids = completions[offset:offset + microbatch]
        sub_w = token_weights[offset:offset + microbatch]
        ids, mask, keep, w_rows = pad_group(prompt_ids, sub_ids, sub_w, pad_id)
        ids_t = torch.tensor(ids, dtype=torch.long, device=model.device)
        mask_t = torch.tensor(mask, dtype=torch.long, device=model.device)
        keep_t = torch.tensor(keep, dtype=torch.bool, device=model.device)
        w_t = torch.tensor(w_rows, dtype=torch.float32, device=model.device)
        width = keep_t.shape[1]

        with torch.no_grad(), ref_context():
            model.eval()
            ref_lp = compute_logprobs(model, ids_t, mask_t, width, temperature, torch)
        model.train()
        pol_lp = compute_logprobs(model, ids_t, mask_t, width, temperature, torch)

        per_sample_loss, mean_kl = dr_grpo_loss_terms(
            pol_lp, ref_lp, w_t, keep_t,
            beta=beta, max_completion_tokens=max_completion_tokens, loss_norm=loss_norm,
        )
        loss = per_sample_loss.sum() / float(n_samples)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError('Nonfinite Dr.GRPO loss encountered')
        loss.backward()
        all_kl.append(mean_kl.detach())
        del ref_lp, pol_lp, per_sample_loss, mean_kl, loss, ids_t, mask_t, keep_t, w_t

    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    optimizer.step()
    return {
        'grad_norm': float(grad_norm),
        'mean_kl': float(torch.cat(all_kl).mean().item()),
    }


def save_actor_atomic(model: Any, start_adapter: Path, target_dir: Path, has_updates: bool) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stage-', dir=target_dir.parent) as tmp_stage:
        staged = Path(tmp_stage) / 'adapter'
        if has_updates:
            model.save_pretrained(staged, selected_adapters=[ACTOR_ADAPTER], safe_serialization=True)
        else:
            copytree(start_adapter, staged)
        staged.rename(target_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', type=Path, help='Local base model directory (auto-resolves Qwen3.5-2B HF cache if omitted)')
    parser.add_argument('--start-adapter', type=Path, help='Starting LoRA adapter directory (also frozen KL anchor unless --ref-adapter is set)')
    parser.add_argument('--ref-adapter', type=Path, help='Optional separate frozen SFT KL reference adapter')
    parser.add_argument('--train-file', type=Path, help='Training JSONL file (normalized APR repair format)')
    parser.add_argument('--cases-from', type=Path, help='Optional historical training_summary.json or plan.json to match ordered case prefix')
    parser.add_argument('--output-dir', type=Path, help='Output directory for weights and audit logs')
    parser.add_argument('--sft-package', type=Path, help='Directory containing aprkit/')
    parser.add_argument('--worker-python', type=str, default=sys.executable, help='Python binary for restricted subprocess execution')
    parser.add_argument('--max-tasks', type=int, default=192, help='Total ordered task count before --skip-tasks')
    parser.add_argument('--skip-tasks', type=int, default=0, help='Skip the first N cases when warm-starting a completed training stage')
    parser.add_argument('--checkpoint-every', type=int, default=48, help='Save intermediate actor adapter every N groups (0 disables)')
    parser.add_argument('--num-generations', type=int, default=4, help='Completions per task group (K)')
    parser.add_argument('--microbatch', type=int, default=1, help='Backward microbatch size (1 gives identical grad with minimal VRAM)')
    parser.add_argument('--max-prompt-tokens', type=int, default=1536)
    parser.add_argument('--max-completion-tokens', type=int, default=768)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--beta', type=float, default=0.02)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--advantage-mode', choices=('dr_grpo', 'grpo', 'rloo'), default='dr_grpo')
    parser.add_argument('--loss-norm', choices=('seq_mean', 'fixed'), default='seq_mean')
    parser.add_argument('--reward-mode', choices=('sceg_aware', 'decoupled'), default='sceg_aware')
    parser.add_argument('--local-assertion-strength', type=float, default=0.35)
    parser.add_argument('--enable-trace', action='store_true', help='Enable P0-2 bounded <trace> prompt & parser')
    parser.add_argument('--max-trace-tokens', type=int, default=DEFAULT_MAX_TRACE_TOKENS)
    parser.add_argument('--model-tag', choices=('qwen35', 'qwen25'), default='qwen35')
    parser.add_argument('--timeout', type=float, default=15.0)
    parser.add_argument('--memory-mb', type=int, default=2048)
    parser.add_argument('--dry-run', action='store_true', help='Validate arguments & aprkit resolution without loading GPU/model')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    aprkit_root = resolve_aprkit_root(args.sft_package)
    if str(aprkit_root) not in sys.path:
        sys.path.insert(0, str(aprkit_root))

    from aprkit.common import read_jsonl, write_json
    from aprkit.execution import Executor
    from aprkit.reward import evaluate_candidate
    from aprkit.task import normalize, parse_answer, prompt as base_prompt, valid_assertion

    config = {
        'version': 'p0-v2',
        'aprkit_root': str(aprkit_root),
        'advantage_mode': args.advantage_mode,
        'loss_norm': args.loss_norm,
        'reward_mode': args.reward_mode,
        'center_local_credit': True,
        'local_assertion_strength': args.local_assertion_strength,
        'enable_trace': args.enable_trace,
        'trace_protocol': TRACE_PROTOCOL if args.enable_trace else 'two-required-blocks-v2',
        'max_trace_tokens': args.max_trace_tokens,
        'max_tasks': args.max_tasks,
        'skip_tasks': args.skip_tasks,
        'checkpoint_every': args.checkpoint_every,
        'cases_from': str(args.cases_from) if args.cases_from else None,
        'num_generations': args.num_generations,
        'microbatch': args.microbatch,
        'max_prompt_tokens': args.max_prompt_tokens,
        'max_completion_tokens': args.max_completion_tokens,
        'temperature': args.temperature,
        'lr': args.lr,
        'beta': args.beta,
        'seed': args.seed,
        'model_tag': args.model_tag,
        'shared_base_dual_adapter': True,
    }

    if args.dry_run:
        print(json.dumps({'dry_run': True, 'config_valid': True, **config}, ensure_ascii=False, indent=2))
        return 0

    for name in ('start_adapter', 'train_file', 'output_dir'):
        if getattr(args, name) is None:
            raise SystemExit(f'--{name.replace("_", "-")} is required outside --dry-run')

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA GPU is required for training')

    raw_rows = [normalize(r) for r in read_jsonl(args.train_file)]
    if args.skip_tasks > 0 and args.cases_from is None:
        raise RuntimeError('--skip-tasks > 0 requires --cases-from pointing to the completed stage plan/summary.')
    all_selected = select_tasks(
        raw_rows, args.cases_from, args.max_tasks, args.seed, min_prefix_cases=args.skip_tasks
    )
    if args.skip_tasks < 0 or args.skip_tasks >= len(all_selected):
        raise RuntimeError(f'Invalid --skip-tasks={args.skip_tasks} for {len(all_selected)} selected tasks')
    tasks = all_selected[args.skip_tasks:]
    total_selected = len(all_selected)
    if not tasks:
        raise RuntimeError('No training tasks loaded')

    ref_adapter = (args.ref_adapter or args.start_adapter).expanduser().resolve()
    start_adapter = args.start_adapter.expanduser().resolve()
    base_model_dir = resolve_base_model(args.base_model, args.model_tag)
    out_dir = args.output_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f'Output directory is not empty: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    config['base_model'] = str(base_model_dir)
    config['start_adapter'] = str(start_adapter)
    config['ref_adapter'] = str(ref_adapter)
    config['selected_cases'] = [t['case_id'] for t in all_selected]
    config['run_cases'] = [t['case_id'] for t in tasks]
    config['distinct_parents'] = len({(t['dataset'], str(t['id'])) for t in all_selected})
    config['run_distinct_parents'] = len({(t['dataset'], str(t['id'])) for t in tasks})
    write_json(out_dir / 'plan.json', config)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, local_files_only=True, trust_remote_code=False)
    if args.model_tag == 'qwen35':
        from transformers import Qwen3_5ForConditionalGeneration
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_model_dir, dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True, use_safetensors=True,
        ).to('cuda')
    else:
        base = AutoModelForCausalLM.from_pretrained(
            base_model_dir, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True, use_safetensors=True,
        ).to('cuda')

    model = PeftModel.from_pretrained(base, start_adapter, is_trainable=True, local_files_only=True)
    config['disabled_dropout_modules'] = disable_model_dropout(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    ref_context, verify_ref = install_shared_base_reference(model, ref_adapter, torch)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    eos_ids = resolve_stop_tokens(model.generation_config.eos_token_id, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]

    gen_cfg = GenerationConfig(
        do_sample=True,
        num_beams=1,
        num_return_sequences=args.num_generations,
        temperature=args.temperature,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_new_tokens=args.max_completion_tokens,
        eos_token_id=eos_ids,
        pad_token_id=pad_id,
        bos_token_id=model.generation_config.bos_token_id,
        use_cache=True,
    )

    counts = Counter()
    with tempfile.TemporaryDirectory(prefix='apr-p0-exec-') as tmp_exec, \
            (out_dir / 'rollouts.jsonl').open('w', encoding='utf-8') as log_f:
        executor = Executor(timeout=args.timeout, memory_mb=args.memory_mb, python=args.worker_python, work_dir=tmp_exec)
        for idx, task in enumerate(tasks, args.skip_tasks + 1):
            set_seed(args.seed + idx - 1)
            if args.enable_trace:
                messages = build_traced_prompt(task)
            elif args.model_tag == 'qwen35':
                messages = paired_prompt(task, base_prompt)
            else:
                messages = base_prompt(task)

            chat_kwargs = {'enable_thinking': False} if args.model_tag == 'qwen35' else {}
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)
            prompt_ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
            if not 0 < len(prompt_ids) <= args.max_prompt_tokens:
                counts['skipped_prompt_budget'] += 1
                continue

            model.eval()
            in_t = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
            with torch.inference_mode():
                generated = model.generate(input_ids=in_t, attention_mask=torch.ones_like(in_t), generation_config=gen_cfg)

            samples = []
            for seq in generated[:, len(prompt_ids):].tolist():
                stop = next((i for i, t in enumerate(seq) if t in eos_ids), None)
                full_ids = seq if stop is None else seq[:stop + 1]
                vis_ids = seq if stop is None else seq[:stop]
                text = tokenizer.decode(vis_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if args.enable_trace:
                    score, trace_info = evaluate_traced_candidate(
                        task, text, executor, evaluate_candidate,
                        tokenizer=tokenizer, max_trace_tokens=args.max_trace_tokens,
                        require_trace=False, candidate_timeout_failure=True,
                    )
                    body_text = trace_info['answer_body']
                else:
                    score = evaluate_candidate(task, text, executor, candidate_timeout_failure=True)
                    trace_info = {'trace_over_budget': False, 'has_trace': False, 'trace_tokens': 0}
                    body_text = text

                diff_flags = None
                if args.reward_mode == 'sceg_aware' and score['format']:
                    parsed = parse_answer(body_text, task['entry_point'])
                    if parsed['valid']:
                        diff_flags = differential_input_flags(task, parsed['tests'], score, executor, valid_assertion)

                parts = decoupled_rewards(
                    score,
                    trace_over_budget=trace_info['trace_over_budget'],
                    reward_mode=args.reward_mode,
                    diff_inputs=diff_flags,
                )
                bounds = byte_token_bounds(tokenizer, vis_ids, text)
                samples.append({
                    'token_ids': full_ids,
                    'visible_token_ids': vis_ids,
                    'response': text,
                    'truncated': stop is None,
                    'token_bounds': bounds,
                    'reward_parts': parts,
                    'trace_info': trace_info,
                    'joint_success': score['joint_success'],
                    'base_pass': bool(score['base']),
                })

            token_weights, group_stats = build_group_token_weights(
                samples,
                advantage_mode=args.advantage_mode,
                local_assertion_strength=args.local_assertion_strength,
                center_local_credit=True,
            )
            update_info = None
            if group_stats['has_signal']:
                update_info = dr_grpo_step(
                    model, ref_context, optimizer, params, prompt_ids,
                    [s['token_ids'] for s in samples], token_weights, pad_id,
                    temperature=args.temperature, beta=args.beta,
                    max_completion_tokens=args.max_completion_tokens,
                    loss_norm=args.loss_norm, microbatch=args.microbatch, torch=torch,
                )
                counts['updates'] += 1
            else:
                counts['zero_signal_groups'] += 1

            counts['groups'] += 1
            counts['decoupled_samples'] += group_stats['decoupled_samples']
            log_row = {
                'group': idx,
                'id': task['id'],
                'case_id': task['case_id'],
                'base_passes': [s['base_pass'] for s in samples],
                'diff_inputs': [s['reward_parts']['has_differential_input'] for s in samples],
                'patch_rewards': [s['reward_parts']['patch_reward'] for s in samples],
                'assertion_rewards': [s['reward_parts']['assertion_reward'] for s in samples],
                'joint_successes': [s['joint_success'] for s in samples],
                'decoupled_samples': group_stats['decoupled_samples'],
                'update': update_info,
            }
            log_f.write(json.dumps(log_row, ensure_ascii=False, allow_nan=False) + '\n')
            log_f.flush()
            kl_str = f" kl={update_info['mean_kl']:.4f}" if update_info else ' SKIP(flat)'
            print(
                f'[{idx}/{total_selected}] {task["id"]} | upd={counts["updates"]} '
                f'| base={sum(log_row["base_passes"])}/{args.num_generations} '
                f'| diff={sum(log_row["diff_inputs"])}/{args.num_generations} '
                f'| joint={sum(log_row["joint_successes"])}/{args.num_generations}{kl_str}',
                flush=True,
            )
            if args.checkpoint_every > 0 and idx % args.checkpoint_every == 0 and idx < total_selected:
                ckpt_dir = out_dir / f'checkpoint-g{idx}'
                save_actor_atomic(model, start_adapter, ckpt_dir, bool(counts['updates']))
                print(f'  -> Saved checkpoint {ckpt_dir}', flush=True)

    verify_ref()
    final_dir = out_dir / 'final_adapter'
    save_actor_atomic(model, start_adapter, final_dir, bool(counts['updates']))
    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    write_json(out_dir / 'training_summary.json', {
        'complete': True,
        'peak_allocated_mib': peak_alloc_mib,
        'counts': dict(counts),
        'config': config,
    })
    print(f'P0 v2 training complete. Peak VRAM={peak_alloc_mib} MiB. Saved actor adapter to {final_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
