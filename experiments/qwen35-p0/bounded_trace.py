"""P0-2: Bounded short trace (micro-CoT) prompt and parser for APR.

Allows a compact `<trace>...</trace>` scratchpad before the JSON assertion block
so small models (1.5B/2B) can explicitly step through 1-2 test inputs to compute
exact expected return values instead of blind-guessing RHS literals.

Stays 100% compatible with the frozen `aprkit.reward.evaluate_candidate` scorer
by stripping a valid `<trace>...</trace>` prefix before scoring while recording
trace length and budget-overrun flags.
"""

from __future__ import annotations

import re
from typing import Any

TRACE_PROTOCOL = 'bounded-trace-two-blocks-v1'
DEFAULT_MAX_TRACE_CHARS = 480
DEFAULT_MAX_TRACE_TOKENS = 128

_LEADING_TRACE_RE = re.compile(r'^\s*<trace>(.*?)</trace>\s*', re.DOTALL)
_FENCE = '```'


def build_traced_prompt(row: dict[str, Any], max_trace_words: int = 60) -> list[dict[str, str]]:
    """Build a chat prompt allowing a strictly bounded <trace> before JSON + Python."""
    entry = row['entry_point']
    content = (
        'Fix the Python function according to the specification. '
        f'First, write a brief <trace>...</trace> block (at most {max_trace_words} words) '
        'showing the bug and step-by-step expected output for 1 to 2 small inputs. '
        'Immediately after </trace>, output exactly one JSON fenced block with 1 to 3 '
        'assertions that pass the correct implementation and expose the bug, followed by '
        'exactly one Python fenced block with the complete fixed code.\n\n'
        'Use this exact layout:\n'
        '<trace>\n'
        'Bug: ... | Input: ... -> Expected: ...\n'
        '</trace>\n'
        f'{_FENCE}json\n'
        f'["assert {entry}(...) == EXPECTED"]\n'
        f'{_FENCE}\n'
        f'{_FENCE}python\n'
        '# Complete corrected Python implementation.\n'
        f'{_FENCE}\n\n'
        'The JSON array must contain 1 to 3 strings starting with `assert ` and calling '
        f'`{entry}`. Use valid JSON double quotes for array items and single quotes for '
        'Python string literals inside them. Assertions may call the entry function, '
        'Python builtins, and math.isclose.\n\n'
        f"Specification:\n{row['question']}\n\n"
        f'Entry point: {entry}\n\n'
        f"Faulty code:\n{_FENCE}python\n{row['buggy_code']}\n{_FENCE}"
    )
    return [{'role': 'user', 'content': content}]


def strip_bounded_trace(
    text: str,
    *,
    tokenizer: Any = None,
    max_trace_tokens: int = DEFAULT_MAX_TRACE_TOKENS,
    max_trace_chars: int = DEFAULT_MAX_TRACE_CHARS,
    require_trace: bool = False,
) -> dict[str, Any]:
    """Extract and validate an optional leading <trace>...</trace> block.

    Returns a dict with:
      - `valid_trace`: bool (False if unclosed <trace> or missing when required)
      - `has_trace`: bool
      - `trace_text`: str
      - `trace_chars`: int
      - `trace_tokens`: int | None
      - `trace_over_budget`: bool
      - `answer_body`: str (the remaining JSON + Python blocks for aprkit scoring)
      - `error`: str | None
    """
    match = _LEADING_TRACE_RE.match(text)
    if not match:
        if '<trace>' in text or '</trace>' in text:
            return {
                'valid_trace': False,
                'has_trace': False,
                'trace_text': '',
                'trace_chars': 0,
                'trace_tokens': 0 if tokenizer is not None else None,
                'trace_over_budget': False,
                'answer_body': text,
                'error': 'malformed or unclosed <trace> tag',
            }
        if require_trace:
            return {
                'valid_trace': False,
                'has_trace': False,
                'trace_text': '',
                'trace_chars': 0,
                'trace_tokens': 0 if tokenizer is not None else None,
                'trace_over_budget': False,
                'answer_body': text,
                'error': 'missing required <trace> block',
            }
        return {
            'valid_trace': True,
            'has_trace': False,
            'trace_text': '',
            'trace_chars': 0,
            'trace_tokens': 0 if tokenizer is not None else None,
            'trace_over_budget': False,
            'answer_body': text,
            'error': None,
        }

    trace_text = match.group(1)
    remainder = text[match.end():]
    if '<trace>' in remainder or '</trace>' in remainder:
        return {
            'valid_trace': False,
            'has_trace': True,
            'trace_text': trace_text,
            'trace_chars': len(trace_text),
            'trace_tokens': None,
            'trace_over_budget': False,
            'answer_body': remainder,
            'error': 'unexpected extra <trace> tag outside prefix',
        }

    trace_chars = len(trace_text.strip())
    trace_tokens = None
    if tokenizer is not None:
        trace_tokens = len(tokenizer(match.group(0), add_special_tokens=False)['input_ids'])
        over_budget = trace_tokens > max_trace_tokens
    else:
        over_budget = trace_chars > max_trace_chars

    return {
        'valid_trace': True,
        'has_trace': True,
        'trace_text': trace_text.strip(),
        'trace_chars': trace_chars,
        'trace_tokens': trace_tokens,
        'trace_over_budget': over_budget,
        'answer_body': remainder,
        'error': None,
    }


def evaluate_traced_candidate(
    row: dict[str, Any],
    text: str,
    executor: Any,
    evaluate_fn: Any,
    *,
    tokenizer: Any = None,
    max_trace_tokens: int = DEFAULT_MAX_TRACE_TOKENS,
    max_trace_chars: int = DEFAULT_MAX_TRACE_CHARS,
    require_trace: bool = False,
    candidate_timeout_failure: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strip bounded trace and run frozen `aprkit.reward.evaluate_candidate`."""
    trace_info = strip_bounded_trace(
        text,
        tokenizer=tokenizer,
        max_trace_tokens=max_trace_tokens,
        max_trace_chars=max_trace_chars,
        require_trace=require_trace,
    )
    if not trace_info['valid_trace']:
        score = evaluate_fn(row, 'invalid trace', executor, candidate_timeout_failure=candidate_timeout_failure)
        score['format_error'] = trace_info['error']
        return score, trace_info

    score = evaluate_fn(
        row,
        trace_info['answer_body'],
        executor,
        candidate_timeout_failure=candidate_timeout_failure,
    )
    return score, trace_info
