"""P0-3 paired evaluation: One-shot Greedy vs. Leak-Free SCEG / TTSV.

Compares on any frozen APR JSONL split (dev100, holdout88, test100):
  - Control: raw one-shot greedy answer (`two-required-blocks-v2` on Qwen3.5)
  - Candidate: SCEG (Self-Consistent Execution Grounding via model's own
    `fixed_code` & public `buggy_code`, 0 extra GPU calls) + optional
    `--max-rounds` execution-feedback revisions.

Audit & cache guarantees:
- Binds `plan.json` (with exact adapter SHA256, dataset SHA256, and SCEG/round
  settings) to `--output-dir` so changing adapters or flags never reads stale cache.
- Reports both standard `严格联合 / 原联合` AND conservative `无删反例严格联合 / 无删反例原联合`
  (requiring the patch to ALSO pass 100% of any valid counterexamples already present
  in the raw initial answer, ruling out gains from pruning failed valid counterexamples).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from bounded_trace import build_traced_prompt, evaluate_traced_candidate
from train_p0 import paired_prompt, resolve_aprkit_root, resolve_base_model, resolve_stop_tokens
from ttsv import run_ttsv


def is_strict_success(score: dict[str, Any]) -> bool:
    refs = score.get('reference_statuses') or []
    return bool(score.get('joint_success')) and bool(refs) and all(r['status'] == 'PASS' for r in refs)


def passes_initial_valid_tests(init_score: dict[str, Any]) -> bool:
    """True iff initial answer had no valid counterexamples OR candidate patch passed all of them."""
    init_valid = init_score.get('valid_tests') or []
    return (not init_valid) or float(init_score.get('consistency', 0.0)) == 1.0


def render_comparison(rows: list[dict[str, Any]], split_name: str, max_rounds: int, enable_sceg: bool) -> str:
    n = len(rows)
    row_metrics = [
        (
            '严格联合',
            lambda r: is_strict_success(r['initial_score']),
            lambda r: is_strict_success(r['final_score']),
        ),
        (
            '严格联合（保守·含原反例）',
            lambda r: is_strict_success(r['initial_score']),
            lambda r: is_strict_success(r['final_score']) and passes_initial_valid_tests(r['initial_score']),
        ),
        (
            '原联合',
            lambda r: bool(r['initial_score']['joint_success']),
            lambda r: bool(r['final_score']['joint_success']),
        ),
        (
            '原联合（保守·含原反例）',
            lambda r: bool(r['initial_score']['joint_success']),
            lambda r: bool(r['final_score']['joint_success']) and passes_initial_valid_tests(r['initial_score']),
        ),
        (
            '有效反例',
            lambda r: bool(r['initial_score'].get('valid_tests')),
            lambda r: bool(r['final_score'].get('valid_tests')),
        ),
        (
            '全断言正确',
            lambda r: bool(r['initial_score'].get('reference_statuses'))
            and all(x['status'] == 'PASS' for x in r['initial_score']['reference_statuses']),
            lambda r: bool(r['final_score'].get('reference_statuses'))
            and all(x['status'] == 'PASS' for x in r['final_score']['reference_statuses']),
        ),
        (
            '补丁通过原测试',
            lambda r: bool(r['initial_score']['base']),
            lambda r: bool(r['final_score']['base']),
        ),
        (
            '格式通过',
            lambda r: bool(r['initial_score']['format']),
            lambda r: bool(r['final_score']['format']),
        ),
    ]
    revised_count = sum(r['revised'] for r in rows)
    extra_calls = sum(r['rounds_used'] for r in rows)
    grounded = sum(r.get('grounded_count', 0) for r in rows)
    pruned = sum(r.get('pruned_count', 0) for r in rows)
    avg_before = sum(len(r['initial_score'].get('reference_statuses') or []) for r in rows) / max(1, n)
    avg_after = sum(len(r['final_score'].get('reference_statuses') or []) for r in rows) / max(1, n)
    mode_tag = f'SCEG={enable_sceg}, max_rounds={max_rounds}'
    lines = [
        f'# P0-3 配对评测报告（{split_name} · {mode_tag}）',
        '',
        f'共 {n} 题；额外模型修正调用 {extra_calls} 次，SCEG 接地断言 {grounded} 条、剪枝 {pruned} 条，'
        f'平均断言数 {avg_before:.2f} → {avg_after:.2f}，实际变更回答 {revised_count} 题。',
        '',
        '| 指标 | One-shot 贪心 | P0-3 闭环 | 净变化 | 新增 / 丢失 |',
        '|---|---:|---:|---:|---:|',
    ]
    details = []
    for label, fn_before, fn_after in row_metrics:
        before = [fn_before(r) for r in rows]
        after = [fn_after(r) for r in rows]
        gains = [r['id'] for r, b, a in zip(rows, before, after, strict=True) if not b and a]
        losses = [r['id'] for r, b, a in zip(rows, before, after, strict=True) if b and not a]
        lines.append(f'| {label} | {sum(before)}/{n} | {sum(after)}/{n} | {sum(after) - sum(before):+d} | {len(gains)} / {len(losses)} |')
        if gains or losses:
            details.append(f'- {label}：新增 {len(gains)} 题（{", ".join(gains) or "无"}），丢失 {len(losses)} 题（{", ".join(losses) or "无"}）。')
    if details:
        lines.extend(['', '## 逐题变化', ''] + details)
    return '\n'.join(lines) + '\n'


def adapter_fingerprint(adapter_dir: Path | None, file_sha256_fn: Any) -> dict[str, str] | None:
    if adapter_dir is None:
        return None
    resolved = adapter_dir.expanduser().resolve()
    files = sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix in ('.json', '.safetensors', '.bin'))
    if not files:
        raise RuntimeError(f'No adapter files found in {resolved}')
    return {p.name: file_sha256_fn(p) for p in files}


def bind_eval_plan(out_dir: Path, plan: dict[str, Any], write_json_fn: Any) -> None:
    plan_path = out_dir / 'plan.json'
    if plan_path.is_file():
        existing = json.loads(plan_path.read_text(encoding='utf-8'))
        if existing != plan:
            raise RuntimeError(
                f'Output directory {out_dir} belongs to a different adapter or evaluation config! '
                'Choose a fresh --output-dir to avoid reading stale cached scores.'
            )
    else:
        cases_dir = out_dir / 'cases'
        if cases_dir.is_dir() and any(cases_dir.iterdir()):
            raise RuntimeError(
                f'Output directory {out_dir} has legacy unbound cached cases without plan.json; '
                'choose a fresh --output-dir.'
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_fn(plan_path, plan)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', type=Path, help='Local base model dir (auto-resolves Qwen3.5-2B HF cache if omitted)')
    parser.add_argument('--adapter', type=Path, help='Optional LoRA adapter directory')
    parser.add_argument('--eval-file', type=Path, help='Evaluation JSONL file (e.g. dev100.jsonl or holdout.jsonl)')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--sft-package', type=Path)
    parser.add_argument('--worker-python', type=str, default=sys.executable)
    parser.add_argument('--max-rounds', type=int, default=0, help='Extra LLM revision rounds after SCEG (default 0 = pure zero-extra-GPU-call SCEG)')
    parser.add_argument('--no-sceg', action='store_true', help='Disable SCEG grounding & pruning')
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--enable-trace', action='store_true')
    parser.add_argument('--model-tag', choices=('qwen35', 'qwen25'), default='qwen35')
    parser.add_argument('--timeout', type=float, default=15.0)
    parser.add_argument('--memory-mb', type=int, default=2048)
    parser.add_argument('--dry-run', action='store_true')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    aprkit_root = resolve_aprkit_root(args.sft_package)
    if str(aprkit_root) not in sys.path:
        sys.path.insert(0, str(aprkit_root))

    from aprkit.common import file_sha256, read_jsonl, write_json
    from aprkit.execution import Executor
    from aprkit.reward import evaluate_candidate
    from aprkit.task import completion, normalize, parse_answer, prompt as base_prompt, valid_assertion

    enable_sceg = not args.no_sceg
    if args.dry_run:
        print(json.dumps({
            'dry_run': True,
            'aprkit_root': str(aprkit_root),
            'enable_sceg': enable_sceg,
            'max_rounds': args.max_rounds,
            'enable_trace': args.enable_trace,
            'model_tag': args.model_tag,
        }, ensure_ascii=False, indent=2))
        return 0

    for name in ('eval_file', 'output_dir'):
        if getattr(args, name) is None:
            raise SystemExit(f'--{name.replace("_", "-")} is required outside --dry-run')

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    eval_file = args.eval_file.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    plan = {
        'model_tag': args.model_tag,
        'adapter_files': adapter_fingerprint(args.adapter, file_sha256),
        'eval_file_sha256': file_sha256(eval_file),
        'enable_sceg': enable_sceg,
        'max_rounds': args.max_rounds,
        'max_new_tokens': args.max_new_tokens,
        'enable_trace': args.enable_trace,
    }
    bind_eval_plan(out_dir, plan, write_json)

    base_model_dir = resolve_base_model(args.base_model, args.model_tag)
    tasks = [normalize(r) for r in read_jsonl(eval_file)]
    cases_dir = out_dir / 'cases'
    cases_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, local_files_only=True, trust_remote_code=False)
    if args.model_tag == 'qwen35':
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_model_dir, dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True, use_safetensors=True,
        ).to('cuda')
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_dir, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True, use_safetensors=True,
        ).to('cuda')
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter.expanduser().resolve(), is_trainable=False, local_files_only=True)
    model.eval()

    eos_ids = resolve_stop_tokens(model.generation_config.eos_token_id, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    gen_cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=eos_ids,
        pad_token_id=pad_id,
        bos_token_id=model.generation_config.bos_token_id,
        use_cache=True,
    )

    chat_kwargs = {'enable_thinking': False} if args.model_tag == 'qwen35' else {}

    def generate_fn(messages: list[dict[str, str]]) -> str:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)
        ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
        in_t = torch.tensor([ids], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            out = model.generate(input_ids=in_t, attention_mask=torch.ones_like(in_t), generation_config=gen_cfg)
        seq = out[0, len(ids):].tolist()
        stop = next((i for i, t in enumerate(seq) if t in eos_ids), len(seq))
        return tokenizer.decode(seq[:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    records = []
    with tempfile.TemporaryDirectory(prefix='apr-p0-ttsv-') as tmp_exec:
        executor = Executor(timeout=args.timeout, memory_mb=args.memory_mb, python=args.worker_python, work_dir=tmp_exec)
        for idx, task in enumerate(tasks, 1):
            cache_path = cases_dir / f'{task["case_id"]}.json'
            if cache_path.is_file():
                row = json.loads(cache_path.read_text(encoding='utf-8'))
                if row.get('case_id') != task['case_id']:
                    raise RuntimeError(f'Corrupted cached case at {cache_path}')
                records.append(row)
                continue

            if args.enable_trace:
                init_messages = build_traced_prompt(task)
            elif args.model_tag == 'qwen35':
                init_messages = paired_prompt(task, base_prompt)
            else:
                init_messages = base_prompt(task)

            ttsv_out = run_ttsv(
                task, init_messages, generate_fn, executor, parse_answer,
                max_rounds=args.max_rounds, allow_trace=args.enable_trace,
                enable_sceg=enable_sceg, valid_assertion_fn=valid_assertion,
                completion_fn=completion,
            )
            if args.enable_trace:
                init_score, _ = evaluate_traced_candidate(task, ttsv_out['initial_response'], executor, evaluate_candidate)
                final_score, _ = evaluate_traced_candidate(task, ttsv_out['final_response'], executor, evaluate_candidate)
            else:
                init_score = evaluate_candidate(task, ttsv_out['initial_response'], executor, candidate_timeout_failure=True)
                final_score = evaluate_candidate(task, ttsv_out['final_response'], executor, candidate_timeout_failure=True)
            row = {
                'id': task['id'],
                'case_id': task['case_id'],
                'rounds_used': ttsv_out['rounds_used'],
                'revised': ttsv_out['revised'],
                'grounded_count': ttsv_out['grounded_count'],
                'pruned_count': ttsv_out['pruned_count'],
                'initial_verified': ttsv_out['initial_verified'],
                'final_verified': ttsv_out['final_verified'],
                'initial_response': ttsv_out['initial_response'],
                'final_response': ttsv_out['final_response'],
                'initial_score': init_score,
                'final_score': final_score,
            }
            write_json(cache_path, row)
            records.append(row)
            print(
                f'[{idx}/{len(tasks)}] {task["id"]} | g={row["grounded_count"]} p={row["pruned_count"]} '
                f'| strict {int(is_strict_success(init_score))}->{int(is_strict_success(final_score))} '
                f'| joint {int(init_score["joint_success"])}->{int(final_score["joint_success"])}',
                flush=True,
            )

    report = render_comparison(records, eval_file.stem, args.max_rounds, enable_sceg)
    write_json(out_dir / 'ttsv_results.json', {'plan': plan, 'rows': records})
    (out_dir / 'comparison.md').write_text(report, encoding='utf-8')
    print(report, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
