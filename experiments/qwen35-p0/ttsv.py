"""P0-3: Leak-free Self-Consistent Execution Grounding (SCEG) & Test-Time Self-Verification (TTSV).

At test time, the problem statement ALREADY provides `question`, `entry_point`,
and `buggy_code`. It NEVER provides `ground_truth` or `test_code`.

Strict leak-free guarantees:
- `public_task_view` strips every oracle field (`ground_truth`, `test_code`,
  `gold_tests`, etc.) before entering verification or grounding.
- Passing oracle fields directly raises `RuntimeError`.

Two complementary leak-free inference stages:
1. **SCEG (Self-Consistent Execution Grounding, 0 extra LLM calls)**:
   - For any generated assertion that fails (`ASSERT_FAIL`) on the model's own
     `fixed_code`, evaluate its call expression on `fixed_code` in the sandbox
     to ground the RHS literal (eliminating 2B mental-arithmetic RHS errors).
     Keep the grounded assertion only if it passes `fixed_code` AND exposes
     `buggy_code`.
   - Prune any remaining assertions that fail on `fixed_code` whenever at least
     one self-consistent assertion exposes `buggy_code`.
2. **TTSV Revision (`max_rounds >= 1`)**:
   - If the grounded draft still fails self-verification (no bug exposure or
     format error), feed real public execution statuses back to the model for
     up to `max_rounds` revisions and pick the best verified candidate.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Callable

from bounded_trace import strip_bounded_trace

SEMANTIC_FAILURES = frozenset({'ASSERT_FAIL', 'PROGRAM_EXCEPTION'})
ALLOWED_PUBLIC_FIELDS = frozenset({'case_id', 'dataset', 'id', 'question', 'entry_point', 'buggy_code'})
_PROBE_START = '__SCEG_VAL__:'
_PROBE_END = ':__SCEG_END__'


def public_task_view(row: dict[str, Any]) -> dict[str, Any]:
    """Return a strictly leak-free view of the task containing NO oracle fields."""
    missing = [k for k in ('case_id', 'dataset', 'id', 'question', 'entry_point', 'buggy_code') if k not in row]
    if missing:
        raise ValueError(f'Missing required public task fields: {missing}')
    return {k: row[k] for k in ALLOWED_PUBLIC_FIELDS}


def _assert_no_oracle(public_row: dict[str, Any]) -> None:
    if 'ground_truth' in public_row or 'test_code' in public_row:
        raise RuntimeError('Oracle fields must NEVER enter test-time grounding or verification')


def _has_entry_call(node: ast.AST, entry: str) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry
        for n in ast.walk(node)
    )


def ground_assertion_rhs_with_fixed(
    public_row: dict[str, Any],
    assertion: str,
    fixed_code: str,
    executor: Any,
    valid_assertion_fn: Callable[[str, str], bool],
) -> str | None:
    """Ground a failing assertion's expected RHS using ONLY `fixed_code` and `buggy_code`."""
    _assert_no_oracle(public_row)
    entry = public_row['entry_point']
    try:
        tree = ast.parse(assertion)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            return None
        test = tree.body[0].test
    except (SyntaxError, ValueError, RecursionError):
        return None

    expr_node = None
    kind = None
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
    ):
        l_has = _has_entry_call(test.left, entry)
        r_has = _has_entry_call(test.comparators[0], entry)
        if l_has and not r_has:
            expr_node, kind = test.left, 'eq_right'
        elif r_has and not l_has:
            expr_node, kind = test.comparators[0], 'eq_left'
    elif (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == 'isclose'
        and len(test.args) >= 2
    ):
        l_has = _has_entry_call(test.args[0], entry)
        r_has = _has_entry_call(test.args[1], entry)
        if l_has and not r_has:
            expr_node, kind = test.args[0], 'isclose_1'
        elif r_has and not l_has:
            expr_node, kind = test.args[1], 'isclose_0'

    if expr_node is None:
        return None

    expr = ast.unparse(expr_node)
    if not valid_assertion_fn(f'assert ({expr}) == None', entry):
        return None

    probe = f'raise ValueError({_PROBE_START!r} + repr({expr}) + {_PROBE_END!r})'
    obs = executor.run(public_row, fixed_code, [probe])[0]
    if obs['status'] == 'INFRA_ERROR':
        raise RuntimeError(f"Infrastructure error during SCEG probe on {public_row['id']}")
    err = obs.get('error', '')
    prefix = 'ValueError: ' + _PROBE_START
    if obs['status'] != 'PROGRAM_EXCEPTION' or not (err.startswith(prefix) and err.endswith(_PROBE_END)):
        return None

    val_str = err[len(prefix):-len(_PROBE_END)]
    try:
        val = ast.literal_eval(val_str)
        if isinstance(val, float) and not math.isfinite(val):
            return None
        val_node = ast.parse(val_str, mode='eval').body
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None

    if kind == 'eq_right':
        test.comparators[0] = val_node
    elif kind == 'eq_left':
        test.left = val_node
    elif kind == 'isclose_1':
        test.args[1] = val_node
    else:
        test.args[0] = val_node

    candidate = ast.unparse(tree)
    if not valid_assertion_fn(candidate, entry):
        return None

    bug_st = executor.run(public_row, public_row['buggy_code'], [candidate])[0]
    fix_st = executor.run(public_row, fixed_code, [candidate])[0]
    if bug_st['status'] == 'INFRA_ERROR' or fix_st['status'] == 'INFRA_ERROR':
        raise RuntimeError(f"Infrastructure error verifying grounded assertion on {public_row['id']}")
    if bug_st['status'] in SEMANTIC_FAILURES and fix_st['status'] == 'PASS':
        return candidate
    return None


def apply_sceg(
    public_row: dict[str, Any],
    response: str,
    executor: Any,
    parse_answer_fn: Callable[[str, str], dict[str, Any]],
    valid_assertion_fn: Callable[[str, str], bool],
    completion_fn: Callable[[list[str], str], str],
    *,
    enable_rhs_grounding: bool = True,
    enable_pruning: bool = True,
    allow_trace: bool = False,
) -> dict[str, Any]:
    """Apply zero-extra-LLM-call Self-Consistent Execution Grounding to a single draft."""
    _assert_no_oracle(public_row)
    prefix = ''
    body = response
    if allow_trace:
        trace_info = strip_bounded_trace(response, require_trace=False)
        if not trace_info['valid_trace']:
            return {'response': response, 'changed': False, 'grounded_count': 0, 'pruned_count': 0}
        if trace_info['has_trace']:
            prefix = response[:len(response) - len(trace_info['answer_body'])]
        body = trace_info['answer_body']

    parsed = parse_answer_fn(body, public_row['entry_point'])
    if not parsed.get('valid'):
        return {'response': response, 'changed': False, 'grounded_count': 0, 'pruned_count': 0}

    tests = list(parsed['tests'])
    code = parsed['code']
    grounded_count = 0
    pruned_count = 0

    current_tests = list(tests)
    if enable_rhs_grounding:
        fix_st = executor.run(public_row, code, current_tests)
        if any(r['status'] == 'INFRA_ERROR' for r in fix_st):
            raise RuntimeError(f"Infrastructure error during SCEG fixed execution on {public_row['id']}")
        updated = []
        for assertion, fst in zip(current_tests, fix_st, strict=True):
            if fst['status'] == 'ASSERT_FAIL':
                grounded = ground_assertion_rhs_with_fixed(
                    public_row, assertion, code, executor, valid_assertion_fn
                )
                if grounded is not None and grounded != assertion:
                    updated.append(grounded)
                    grounded_count += 1
                    continue
            updated.append(assertion)
        current_tests = list(dict.fromkeys(updated))

    if enable_pruning and len(current_tests) > 1:
        bug_st = executor.run(public_row, public_row['buggy_code'], current_tests)
        fix_st = executor.run(public_row, code, current_tests)
        if any(r['status'] == 'INFRA_ERROR' for r in bug_st + fix_st):
            raise RuntimeError(f"Infrastructure error during SCEG pruning on {public_row['id']}")
        kept = [a for a, f in zip(current_tests, fix_st, strict=True) if f['status'] == 'PASS']
        has_kill = any(
            b['status'] in SEMANTIC_FAILURES and f['status'] == 'PASS'
            for b, f in zip(bug_st, fix_st, strict=True)
        )
        if kept and has_kill and len(kept) < len(current_tests):
            pruned_count = len(current_tests) - len(kept)
            current_tests = kept

    changed = current_tests != tests
    new_response = prefix + completion_fn(current_tests, code) if changed else response
    return {
        'response': new_response,
        'changed': changed,
        'grounded_count': grounded_count,
        'pruned_count': pruned_count,
    }


def verify_draft_on_public_inputs(
    public_row: dict[str, Any],
    response: str,
    executor: Any,
    parse_answer_fn: Callable[[str, str], dict[str, Any]],
    *,
    allow_trace: bool = False,
) -> dict[str, Any]:
    """Check format, bug-exposure on `buggy_code`, and self-consistency on `fixed_code`."""
    _assert_no_oracle(public_row)

    body = response
    if allow_trace:
        trace_info = strip_bounded_trace(response, require_trace=False)
        if not trace_info['valid_trace']:
            return {
                'format_ok': False,
                'error': trace_info['error'],
                'tests': [],
                'code': '',
                'bug_statuses': [],
                'fixed_statuses': [],
                'exposing_indices': [],
                'self_consistent': False,
                'verified': False,
                'infra_error': False,
                'rank_score': (0, 0, 0, 0),
            }
        body = trace_info['answer_body']

    parsed = parse_answer_fn(body, public_row['entry_point'])
    if not parsed.get('valid'):
        return {
            'format_ok': False,
            'error': parsed.get('error', 'invalid format'),
            'tests': [],
            'code': '',
            'bug_statuses': [],
            'fixed_statuses': [],
            'exposing_indices': [],
            'self_consistent': False,
            'verified': False,
            'infra_error': False,
            'rank_score': (0, 0, 0, 0),
        }

    tests = parsed['tests']
    code = parsed['code']
    bug_statuses = executor.run(public_row, public_row['buggy_code'], tests)
    fixed_statuses = executor.run(public_row, code, tests)

    if any(r['status'] == 'INFRA_ERROR' for r in bug_statuses + fixed_statuses):
        raise RuntimeError(f"Execution infrastructure error during TTSV on {public_row['id']}")

    exposing_indices = [
        i for i, st in enumerate(bug_statuses)
        if st['status'] in SEMANTIC_FAILURES
    ]
    fixed_pass_all = bool(fixed_statuses) and all(st['status'] == 'PASS' for st in fixed_statuses)
    fixed_pass_exposing = bool(exposing_indices) and all(
        fixed_statuses[i]['status'] == 'PASS' for i in exposing_indices
    )
    verified = bool(exposing_indices) and fixed_pass_all

    rank_score = (
        int(verified),
        int(fixed_pass_exposing),
        1,
        sum(st['status'] == 'PASS' for st in fixed_statuses),
    )

    return {
        'format_ok': True,
        'error': None,
        'tests': tests,
        'code': code,
        'bug_statuses': bug_statuses,
        'fixed_statuses': fixed_statuses,
        'exposing_indices': exposing_indices,
        'self_consistent': fixed_pass_all,
        'verified': verified,
        'infra_error': False,
        'rank_score': rank_score,
    }


def build_revision_messages(
    initial_messages: list[dict[str, str]],
    previous_response: str,
    verification: dict[str, Any],
    entry_point: str,
) -> list[dict[str, str]]:
    """Build a compact follow-up user turn reporting public execution feedback."""
    lines = ['Execution check on the faulty code and your candidate fix found issues:']
    if not verification['format_ok']:
        lines.append(f"- Output format error: {verification['error']}.")
    else:
        for idx, (test, bug_st, fix_st) in enumerate(
            zip(verification['tests'], verification['bug_statuses'], verification['fixed_statuses'], strict=True),
            1,
        ):
            bug_desc = bug_st['status'] + (f" ({bug_st['error']})" if bug_st.get('error') else '')
            fix_desc = fix_st['status'] + (f" ({fix_st['error']})" if fix_st.get('error') else '')
            lines.append(f'- Assertion {idx}: `{test}` -> faulty_code: {bug_desc}; your_fix: {fix_desc}')
        if not verification['exposing_indices']:
            lines.append('- None of your assertions failed on the faulty code. Write at least one assertion that exposes the bug.')
        if not verification['self_consistent']:
            lines.append('- Your candidate fix failed one or more of your own assertions. Re-check both the expected output and your fix.')

    lines.append(
        'Revise your answer so every assertion matches the specification, at least one assertion fails on the faulty code, '
        f'and your fixed `{entry_point}` passes all assertions. Return the required fenced block format only.'
    )

    return [
        *initial_messages,
        {'role': 'assistant', 'content': previous_response},
        {'role': 'user', 'content': '\n'.join(lines)},
    ]


def run_ttsv(
    row: dict[str, Any],
    initial_messages: list[dict[str, str]],
    generate_fn: Callable[[list[dict[str, str]]], str],
    executor: Any,
    parse_answer_fn: Callable[[str, str], dict[str, Any]],
    *,
    max_rounds: int = 0,
    allow_trace: bool = False,
    enable_sceg: bool = True,
    valid_assertion_fn: Callable[[str, str], bool] | None = None,
    completion_fn: Callable[[list[str], str], str] | None = None,
) -> dict[str, Any]:
    """Run one-shot generation + optional SCEG grounding/pruning + optional revision rounds."""
    public_row = public_task_view(row)
    messages = list(initial_messages)
    history: list[dict[str, Any]] = []

    raw_initial = ''
    best_response = ''
    best_verification: dict[str, Any] | None = None
    total_grounded = 0
    total_pruned = 0

    for round_idx in range(max_rounds + 1):
        raw_response = generate_fn(messages)
        if round_idx == 0:
            raw_initial = raw_response

        candidate_response = raw_response
        sceg_info = {'changed': False, 'grounded_count': 0, 'pruned_count': 0}
        if enable_sceg and valid_assertion_fn is not None and completion_fn is not None:
            sceg_info = apply_sceg(
                public_row,
                raw_response,
                executor,
                parse_answer_fn,
                valid_assertion_fn,
                completion_fn,
                allow_trace=allow_trace,
            )
            candidate_response = sceg_info['response']
            total_grounded += sceg_info['grounded_count']
            total_pruned += sceg_info['pruned_count']

        verification = verify_draft_on_public_inputs(
            public_row,
            candidate_response,
            executor,
            parse_answer_fn,
            allow_trace=allow_trace,
        )
        history.append({
            'round': round_idx,
            'raw_response': raw_response,
            'response': candidate_response,
            'sceg_changed': sceg_info['changed'],
            'grounded_count': sceg_info['grounded_count'],
            'pruned_count': sceg_info['pruned_count'],
            'verified': verification['verified'],
            'format_ok': verification['format_ok'],
            'exposing_count': len(verification['exposing_indices']),
            'self_consistent': verification['self_consistent'],
            'rank_score': list(verification['rank_score']),
            'error': verification['error'],
        })
        if best_verification is None or verification['rank_score'] > best_verification['rank_score']:
            best_response = candidate_response
            best_verification = verification

        if verification['verified'] or round_idx == max_rounds:
            break

        messages = build_revision_messages(
            initial_messages,
            candidate_response,
            verification,
            public_row['entry_point'],
        )

    assert best_verification is not None
    return {
        'initial_response': raw_initial,
        'final_response': best_response,
        'initial_verified': history[0]['verified'],
        'final_verified': best_verification['verified'],
        'rounds_used': len(history) - 1,
        'revised': best_response != raw_initial,
        'grounded_count': total_grounded,
        'pruned_count': total_pruned,
        'history': history,
    }
