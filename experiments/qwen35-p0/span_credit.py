"""P0-1 v2: Span-decoupled credit assignment, differential input reward & Dr.GRPO/seq-mean loss.

Improvements in v2 over v1:
1. Zero-mean centered per-assertion local credit within each sample so flat groups
   (e.g. 4/4 identical) produce exact zero signal and are skipped cleanly (no
   uncentered off-SFT KL drift).
2. `sceg_aware` reward mode: during training, checks whether an assertion with a
   wrong RHS still chose a bug-differentiating input (`ground_truth(x) != buggy(x)`),
   directly optimizing the two capabilities SCEG cannot invent:
     (a) patch correctness (`base_pass`)
     (b) bug-differentiating input discovery.
3. Configurable `loss_norm`: `seq_mean` (default in v2, preserves full effective
   gradient scale on ~120-token patches while keeping Dr.GRPO's no-std advantage)
   or `fixed` (original Dr.GRPO constant denominator).
"""

from __future__ import annotations

import ast
import json
import math
import re
import statistics
from typing import Any, Callable

JSON_BLOCK_RE = re.compile(r'```json[ \t]*\r?\n(.*?)```', re.DOTALL)
PYTHON_BLOCK_RE = re.compile(r'```python[ \t]*\r?\n(.*?)```', re.DOTALL)
TRACE_BLOCK_RE = re.compile(r'<trace>(.*?)</trace>', re.DOTALL)

SEMANTIC_FAILURES = frozenset({'ASSERT_FAIL', 'PROGRAM_EXCEPTION'})
_DIFF_START = '__DIFF_VAL__:'
_DIFF_END = ':__DIFF_END__'


def dr_grpo_advantages(values: list[float]) -> list[float]:
    """Dr.GRPO unbiased mean-centered advantage (no std division)."""
    if len(values) < 2 or min(values) == max(values):
        return [0.0] * len(values)
    mean = statistics.mean(values)
    return [v - mean for v in values]


def standard_grpo_advantages(values: list[float], eps: float = 1e-4) -> list[float]:
    """Standard GRPO z-score advantage."""
    if len(values) < 2 or min(values) == max(values):
        return [0.0] * len(values)
    mean = statistics.mean(values)
    scale = statistics.stdev(values) + eps
    return [(v - mean) / scale for v in values]


def compute_advantages(values: list[float], mode: str = 'dr_grpo') -> list[float]:
    if mode == 'dr_grpo':
        return dr_grpo_advantages(values)
    if mode == 'grpo':
        return standard_grpo_advantages(values)
    if mode == 'rloo':
        if len(values) < 2 or min(values) == max(values):
            return [0.0] * len(values)
        total = sum(values)
        n = len(values) - 1
        return [v - (total - v) / n for v in values]
    raise ValueError(f'Unsupported advantage mode: {mode}')


def _has_entry_call(node: ast.AST, entry: str) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry
        for n in ast.walk(node)
    )


def extract_entry_call_expr(assertion: str, entry: str) -> str | None:
    """Extract the entry-point call expression `f(...)` from `assert f(...) == y` or `isclose`."""
    try:
        tree = ast.parse(assertion)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            return None
        test = tree.body[0].test
    except (SyntaxError, ValueError, RecursionError):
        return None

    expr_node = None
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
    ):
        l_has = _has_entry_call(test.left, entry)
        r_has = _has_entry_call(test.comparators[0], entry)
        if l_has and not r_has:
            expr_node = test.left
        elif r_has and not l_has:
            expr_node = test.comparators[0]
    elif (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == 'isclose'
        and len(test.args) >= 2
    ):
        l_has = _has_entry_call(test.args[0], entry)
        r_has = _has_entry_call(test.args[1], entry)
        if l_has and not r_has:
            expr_node = test.args[0]
        elif r_has and not l_has:
            expr_node = test.args[1]

    return ast.unparse(expr_node) if expr_node is not None else None


def _probe_value(row: dict[str, Any], code: str, expr: str, executor: Any) -> tuple[str, Any]:
    probe = f'raise ValueError({_DIFF_START!r} + repr({expr}) + {_DIFF_END!r})'
    obs = executor.run(row, code, [probe])[0]
    if obs['status'] == 'INFRA_ERROR':
        raise RuntimeError(f"Infrastructure error during differential probe on {row['id']}")
    err = obs.get('error', '')
    prefix = 'ValueError: ' + _DIFF_START
    if obs['status'] == 'PROGRAM_EXCEPTION' and err.startswith(prefix) and err.endswith(_DIFF_END):
        val_str = err[len(prefix):-len(_DIFF_END)]
        try:
            val = ast.literal_eval(val_str)
            if isinstance(val, float) and not math.isfinite(val):
                return 'NONFINITE', None
            return 'OK', val
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return 'NONLITERAL', val_str
    if obs['status'] in SEMANTIC_FAILURES:
        return 'EXCEPTION', err
    return obs['status'], None


def differential_input_flags(
    row: dict[str, Any],
    tests: list[str],
    score: dict[str, Any],
    executor: Any,
    valid_assertion_fn: Callable[[str, str], bool],
) -> list[bool]:
    """Training-only check: does each assertion's input distinguish `ground_truth` from `buggy_code`?

    - If `ref PASS` & `bug in SEMANTIC_FAILURES`: True immediately (zero extra probes).
    - If `ref PASS` & `bug PASS`: False immediately (zero extra probes).
    - If `ref ASSERT_FAIL`: probe `ground_truth(x)` vs `buggy_code(x)` to see if the
      chosen input `x` actually triggers a behavioral difference (even though RHS was miscalculated).
    """
    refs = score.get('reference_statuses') or []
    bugs = score.get('bug_statuses') or []
    entry = row['entry_point']
    flags: list[bool] = []
    for assertion, ref, bug in zip(tests, refs, bugs, strict=True):
        if ref['status'] == 'PASS':
            flags.append(bug['status'] in SEMANTIC_FAILURES)
            continue
        if ref['status'] != 'ASSERT_FAIL':
            flags.append(False)
            continue
        expr = extract_entry_call_expr(assertion, entry)
        if expr is None or not valid_assertion_fn(f'assert ({expr}) == None', entry):
            flags.append(False)
            continue
        gt_kind, gt_val = _probe_value(row, row['ground_truth'], expr, executor)
        if gt_kind != 'OK':
            flags.append(False)
            continue
        bug_kind, bug_val = _probe_value(row, row['buggy_code'], expr, executor)
        if bug_kind == 'EXCEPTION':
            flags.append(True)
        elif bug_kind == 'OK':
            if isinstance(gt_val, float) and isinstance(bug_val, float):
                flags.append(not math.isclose(gt_val, bug_val, rel_tol=1e-7, abs_tol=1e-6))
            else:
                flags.append(gt_val != bug_val or type(gt_val) is not type(bug_val))
        else:
            flags.append(False)
    return flags


def decoupled_rewards(
    score: dict[str, Any],
    *,
    trace_over_budget: bool = False,
    reward_mode: str = 'sceg_aware',
    diff_inputs: list[bool] | None = None,
) -> dict[str, Any]:
    """Compute separate patch reward, assertion reward, and per-assertion credits.

    Notice that `patch_reward` depends ONLY on format, base test pass, and
    consistency on valid counterexamples — never zeroed out by a wrong extra
    assertion (Q=0).
    """
    if score.get('infra_error'):
        raise RuntimeError(f"Infrastructure error cannot be scored: {score.get('case_id')}")
    if not score.get('format'):
        return {
            'format_ok': False,
            'patch_reward': 0.0,
            'assertion_reward': 0.0,
            'trace_reward': 0.0,
            'per_assertion_credits': [],
            'all_correct': False,
            'has_counterexample': False,
            'has_differential_input': False,
        }

    refs = score.get('reference_statuses') or []
    bugs = score.get('bug_statuses') or []
    if len(refs) != len(bugs) or not refs:
        raise ValueError('Mismatched or empty reference/bug assertion statuses')

    if diff_inputs is None:
        diff_inputs = [
            r['status'] == 'PASS' and b['status'] in SEMANTIC_FAILURES
            for r, b in zip(refs, bugs, strict=True)
        ]

    per_assertion: list[float] = []
    pass_count = 0
    expose_count = 0
    diff_count = 0
    for ref, bug, is_diff in zip(refs, bugs, diff_inputs, strict=True):
        ref_pass = ref['status'] == 'PASS'
        bug_kill = bug['status'] in SEMANTIC_FAILURES
        if ref_pass:
            pass_count += 1
        if is_diff:
            diff_count += 1
        if ref_pass and bug_kill:
            expose_count += 1
            per_assertion.append(1.0)
        elif reward_mode == 'sceg_aware' and is_diff:
            # Right bug-differentiating input, miscalculated RHS: positive vs useless,
            # strictly below exact counterexample (+1.0).
            per_assertion.append(0.5)
        elif ref_pass:
            per_assertion.append(0.15 if reward_mode == 'sceg_aware' else 0.25)
        else:
            per_assertion.append(-0.5 if reward_mode == 'sceg_aware' else -1.0)

    all_correct = pass_count == len(refs)
    has_counterexample = expose_count > 0
    has_diff_input = diff_count > 0
    base_pass = float(score.get('base', 0.0))
    consistency = float(score.get('consistency', 0.0))

    if reward_mode == 'sceg_aware':
        patch_reward = 0.85 * base_pass + (0.15 * consistency if has_counterexample else 0.0)
        pass_rate = pass_count / len(refs)
        assertion_reward = (
            0.40 * float(has_diff_input)
            + 0.30 * float(has_counterexample)
            + 0.20 * pass_rate
            + 0.10 * float(all_correct and has_counterexample)
        )
    else:
        patch_reward = 0.8 * base_pass + (0.2 * consistency if has_counterexample else 0.0)
        pass_rate = pass_count / len(refs)
        expose_rate = expose_count / len(refs)
        assertion_reward = (
            0.35 * pass_rate
            + 0.35 * float(has_counterexample)
            + 0.15 * expose_rate
            + 0.15 * float(all_correct and has_counterexample)
        )

    trace_reward = 0.5 * patch_reward + 0.5 * assertion_reward
    if trace_over_budget:
        trace_reward = max(0.0, trace_reward - 0.5)

    return {
        'format_ok': True,
        'patch_reward': patch_reward,
        'assertion_reward': assertion_reward,
        'trace_reward': trace_reward,
        'per_assertion_credits': per_assertion,
        'all_correct': all_correct,
        'has_counterexample': has_counterexample,
        'has_differential_input': has_diff_input,
    }


def byte_token_bounds(tokenizer: Any, token_ids: list[int], response: str) -> list[tuple[int, int]] | None:
    """Map each token index to its exact UTF-8 byte range [start, end) in response."""
    if not token_ids:
        return []
    response_bytes = response.encode('utf-8')

    if hasattr(tokenizer, 'convert_ids_to_tokens') and hasattr(tokenizer, 'get_added_vocab'):
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        byte_map = {chr(i): i for i in visible}
        byte_map.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if chr(b) not in byte_map)})
        added = {i: tok.encode('utf-8') for tok, i in tokenizer.get_added_vocab().items()}
        try:
            tokens = tokenizer.convert_ids_to_tokens(token_ids)
            pieces = [
                added[i] if i in added else bytes(byte_map[c] for c in tok)
                for i, tok in zip(token_ids, tokens, strict=True)
            ]
            if b''.join(pieces) == response_bytes:
                bounds: list[tuple[int, int]] = []
                cursor = 0
                for piece in pieces:
                    bounds.append((cursor, cursor + len(piece)))
                    cursor += len(piece)
                return bounds
        except (KeyError, TypeError, ValueError):
            pass

    if hasattr(tokenizer, 'decode'):
        pieces = [
            tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False).encode('utf-8')
            for tid in token_ids
        ]
        if b''.join(pieces) == response_bytes:
            bounds = []
            cursor = 0
            for piece in pieces:
                bounds.append((cursor, cursor + len(piece)))
                cursor += len(piece)
            return bounds

    return None


def locate_response_spans(response: str) -> dict[str, Any]:
    """Locate UTF-8 byte spans for trace, JSON block, each assertion, and Python block."""
    spans: dict[str, Any] = {
        'trace': None,
        'json_block': None,
        'python_block': None,
        'assertions': [],
    }

    def char_to_byte(pos: int) -> int:
        return len(response[:pos].encode('utf-8'))

    trace_m = TRACE_BLOCK_RE.search(response)
    if trace_m:
        spans['trace'] = (char_to_byte(trace_m.start()), char_to_byte(trace_m.end()))

    json_m = JSON_BLOCK_RE.search(response)
    if json_m:
        spans['json_block'] = (char_to_byte(json_m.start()), char_to_byte(json_m.end()))
        body = json_m.group(1)
        body_start = json_m.start(1)
        try:
            cursor = body.index('[') + 1
            decoder = json.JSONDecoder()
            seen: dict[str, int] = {}
            while cursor < len(body):
                cursor += len(body[cursor:]) - len(body[cursor:].lstrip())
                if cursor >= len(body) or body[cursor] == ']':
                    break
                value, end = decoder.raw_decode(body, cursor)
                if isinstance(value, str):
                    try:
                        normalized = ast.unparse(ast.parse(value))
                    except SyntaxError:
                        normalized = value
                    idx = seen.setdefault(normalized, len(seen))
                    spans['assertions'].append((
                        idx,
                        char_to_byte(body_start + cursor),
                        char_to_byte(body_start + end),
                    ))
                cursor = end + len(body[end:]) - len(body[end:].lstrip())
                if cursor < len(body) and body[cursor] == ',':
                    cursor += 1
        except (ValueError, json.JSONDecodeError):
            spans['assertions'] = []

    py_m = PYTHON_BLOCK_RE.search(response)
    if py_m:
        spans['python_block'] = (char_to_byte(py_m.start()), char_to_byte(py_m.end()))

    return spans


def centered_local_credits(credits: list[float]) -> list[float]:
    """Zero-mean center per-assertion credits within one response (zero bias on uniform assertions)."""
    if len(credits) < 2 or min(credits) == max(credits):
        return [0.0] * len(credits)
    mean = statistics.mean(credits)
    return [c - mean for c in credits]


def build_group_token_weights(
    samples: list[dict[str, Any]],
    *,
    advantage_mode: str = 'dr_grpo',
    local_assertion_strength: float = 0.35,
    center_local_credit: bool = True,
    require_group_contrast: bool = True,
    eos_weight_source: str = 'patch',
) -> tuple[list[list[float]], dict[str, Any]]:
    """Build per-token advantage weights for a group of K completions."""
    patch_rewards = [s['reward_parts']['patch_reward'] for s in samples]
    assertion_rewards = [s['reward_parts']['assertion_reward'] for s in samples]
    trace_rewards = [s['reward_parts']['trace_reward'] for s in samples]

    patch_advs = compute_advantages(patch_rewards, mode=advantage_mode)
    assertion_advs = compute_advantages(assertion_rewards, mode=advantage_mode)
    trace_advs = compute_advantages(trace_rewards, mode=advantage_mode)
    has_group_contrast = any(a != 0.0 for a in patch_advs) or any(a != 0.0 for a in assertion_advs)
    if require_group_contrast and not has_group_contrast:
        zero_weights = [[0.0] * len(s['token_ids']) for s in samples]
        return zero_weights, {
            'patch_advs': patch_advs,
            'assertion_advs': assertion_advs,
            'trace_advs': trace_advs,
            'has_signal': False,
            'decoupled_samples': 0,
            'local_assertion_tokens': 0,
        }

    all_weights: list[list[float]] = []
    stats = {
        'patch_advs': patch_advs,
        'assertion_advs': assertion_advs,
        'trace_advs': trace_advs,
        'has_signal': False,
        'decoupled_samples': 0,
        'local_assertion_tokens': 0,
    }

    for sample, p_adv, a_adv, t_adv in zip(samples, patch_advs, assertion_advs, trace_advs, strict=True):
        n_total = len(sample['token_ids'])
        n_vis = len(sample['visible_token_ids'])
        parts = sample['reward_parts']
        bounds = sample.get('token_bounds')

        joint_adv = 0.5 * p_adv + 0.5 * a_adv
        if not parts['format_ok'] or bounds is None or len(bounds) != n_vis:
            weights = [joint_adv] * n_total
            all_weights.append(weights)
            continue

        spans = locate_response_spans(sample['response'])
        if spans['json_block'] is None or spans['python_block'] is None:
            weights = [joint_adv] * n_total
            all_weights.append(weights)
            continue

        stats['decoupled_samples'] += 1
        weights = [0.0] * n_total
        trace_span = spans['trace']
        json_span = spans['json_block']
        py_span = spans['python_block']
        raw_credits = parts['per_assertion_credits']
        local_credits = centered_local_credits(raw_credits) if center_local_credit else raw_credits

        for i, (left, right) in enumerate(bounds):
            if py_span[0] <= left and right <= py_span[1]:
                weights[i] = p_adv
            elif json_span[0] <= left and right <= json_span[1]:
                w = a_adv
                if local_assertion_strength > 0.0 and local_credits:
                    for idx, a_left, a_right in spans['assertions']:
                        if idx < len(local_credits) and a_left <= left and right <= a_right:
                            if local_credits[idx] != 0.0:
                                w += local_assertion_strength * local_credits[idx]
                                stats['local_assertion_tokens'] += 1
                            break
                weights[i] = w
            elif trace_span is not None and trace_span[0] <= left and right <= trace_span[1]:
                weights[i] = t_adv
            else:
                weights[i] = joint_adv

        eos_adv = p_adv if eos_weight_source == 'patch' else joint_adv
        for i in range(n_vis, n_total):
            weights[i] = eos_adv

        all_weights.append(weights)

    stats['has_signal'] = any(any(w != 0.0 for w in row) for row in all_weights)
    return all_weights, stats


def dr_grpo_loss_terms(
    actor_logprobs: Any,
    ref_logprobs: Any,
    token_weights: Any,
    keep_mask: Any,
    beta: float,
    max_completion_tokens: int,
    loss_norm: str = 'seq_mean',
) -> tuple[Any, Any]:
    """Compute per-sample policy + KL loss.

    Args:
        loss_norm:
          - `seq_mean` (v2 default): divides by each sample's active token count
            so patch gradients keep full effective step size while retaining
            Dr.GRPO's no-std-division advantage stability.
          - `fixed`: divides by fixed `max_completion_tokens` (strict Dr.GRPO).
    """
    if max_completion_tokens <= 0:
        raise ValueError('max_completion_tokens must be positive')
    if loss_norm not in ('seq_mean', 'fixed'):
        raise ValueError(f'Unsupported loss_norm: {loss_norm}')
    actor = actor_logprobs.masked_fill(~keep_mask, 0.0)
    reference = ref_logprobs.masked_fill(~keep_mask, 0.0)
    delta = reference - actor
    kl = (delta.expm1() - delta).masked_fill(~keep_mask, 0.0)
    ratio = (actor - actor.detach()).exp()
    weighted_policy = (token_weights * ratio).masked_fill(~keep_mask, 0.0)
    lengths = keep_mask.sum(dim=1).clamp_min(1)
    mean_kl = kl.sum(dim=1) / lengths
    if loss_norm == 'seq_mean':
        policy_term = weighted_policy.sum(dim=1) / lengths
        kl_term = mean_kl
    else:
        denom = float(max_completion_tokens)
        policy_term = weighted_policy.sum(dim=1) / denom
        kl_term = kl.sum(dim=1) / denom
    return -policy_term + beta * kl_term, mean_kl
