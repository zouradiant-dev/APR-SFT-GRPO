"""One greedy answer per task from a native (unmerged) actor adapter."""
import argparse
import json
from pathlib import Path

from aprkit.common import file_sha256, write_json
from aprkit.task import prompt
from aprkit.reward import evaluate_candidate
from dataset_io import load_tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', required=True)
    p.add_argument('--adapter', required=True)
    p.add_argument('--tasks', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists() or output.with_suffix('.summary.json').exists():
        raise ValueError('Choose a new output file')
    rows = load_tasks(args.tasks)
    from aprkit.training import require_gpu
    from aprkit.execution import Executor
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    torch = require_gpu()
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.apply_chat_template(prompt(row), tokenize=True, add_generation_prompt=True) for row in rows]
    if any(len(v)>1536 for v in ids):
        raise ValueError('Evaluation prompt exceeds the fixed 1536-token budget')
    base = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).to('cuda:0').eval()
    model.config.use_cache = True
    executor = Executor(timeout=15.0, memory_mb=2048)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output.with_suffix('.manifest.json'), {'input_sha256':file_sha256(args.tasks),
            'adapter_sha256':file_sha256(Path(args.adapter)/'adapter_model.safetensors'),
            'generation':{'seed':42,'do_sample':False,'max_prompt_length':1536,'max_new_tokens':1024}})
    results = []
    with output.open('x', encoding='utf-8') as f:
        for row, tokens in zip(rows, ids):
            inputs = torch.tensor([tokens], dtype=torch.long, device='cuda:0')
            with torch.inference_mode():
                generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                    max_new_tokens=1024, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
            response = tokenizer.decode(generated[0,len(tokens):],skip_special_tokens=True)
            result = evaluate_candidate(row, response, executor, candidate_timeout_failure=True)
            result['response'] = response
            f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
            if result['infra_error']:
                raise RuntimeError('Infrastructure failure; partial output retained')
            results.append(result)
            print(json.dumps({'done':len(results),'total':len(rows)}),flush=True)
    strict = sum(v['joint_success'] and bool(v.get('reference_statuses')) and
                 all(s['status']=='PASS' for s in v['reference_statuses']) for v in results)
    write_json(output.with_suffix('.summary.json'), {'records':len(results),
          'joint_success':sum(v['joint_success'] for v in results)/len(results),
          'strict_success':strict/len(results),'complete':True})


if __name__ == '__main__':
    main()
