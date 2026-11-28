"""CPU unit tests for P0-1 (Span-Decoupled Dr.GRPO), P0-2 (Bounded Trace), and P0-3 (TTSV)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from train_p0 import disable_model_dropout, main as train_main, resolve_aprkit_root, select_tasks
from eval_p0 import bind_eval_plan, main as eval_main, passes_initial_valid_tests, render_comparison
from bounded_trace import build_traced_prompt, evaluate_traced_candidate, strip_bounded_trace
from span_credit import (
    build_group_token_weights,
    byte_token_bounds,
    centered_local_credits,
    compute_advantages,
    decoupled_rewards,
    differential_input_flags,
    dr_grpo_advantages,
    dr_grpo_loss_terms,
    locate_response_spans,
)
from ttsv import apply_sceg, public_task_view, run_ttsv, verify_draft_on_public_inputs

APRKIT_ROOT = resolve_aprkit_root(None)
if str(APRKIT_ROOT) not in sys.path:
    sys.path.insert(0, str(APRKIT_ROOT))

from aprkit.execution import Executor
from aprkit.reward import evaluate_candidate
from aprkit.task import completion, normalize, parse_answer, valid_assertion


class CharTokenizer:
    """Minimal deterministic byte/char tokenizer for exact span alignment tests."""

    def encode_ids(self, text: str) -> list[int]:
        return list(text.encode('utf-8'))

    def decode(self, ids: list[int], **kwargs) -> str:
        return bytes(ids).decode('utf-8')

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {'input_ids': self.encode_ids(text)}


def sample_task() -> dict:
    return normalize({
        'dataset': 'mbpp',
        'id': 'MBPP/test_add',
        'question': 'Return the sum of two integers a and b.',
        'entry_point': 'add',
        'ground_truth': 'def add(a, b):\n    return a + b\n',
        'buggy_code': 'def add(a, b):\n    return a - b\n',
        'test_code': 'assert add(2, 3) == 5\nassert add(0, 4) == 4\n',
    })


class SpanDecoupledDrGRPOTests(unittest.TestCase):
    def test_wrong_extra_assertion_does_not_penalize_correct_patch(self):
        tok = CharTokenizer()
        row = sample_task()
        # Sample 1: correct patch + 1 valid counterexample + 1 WRONG extra assertion (Q=0!)
        resp_good_patch_mixed_assert = completion(
            ['assert add(2, 3) == 5', 'assert add(1, 1) == 99'],
            'def add(a, b):\n    return a + b\n',
        )
        # Sample 2: broken patch + 1 valid counterexample
        resp_bad_patch_good_assert = completion(
            ['assert add(2, 3) == 5'],
            'def add(a, b):\n    return a * b\n',
        )

        with tempfile.TemporaryDirectory(prefix='p0-test-span-') as tmp:
            executor = Executor(timeout=5.0, memory_mb=2048, work_dir=tmp)
            score1 = evaluate_candidate(row, resp_good_patch_mixed_assert, executor, candidate_timeout_failure=True)
            score2 = evaluate_candidate(row, resp_bad_patch_good_assert, executor, candidate_timeout_failure=True)

        parts1 = decoupled_rewards(score1)
        parts2 = decoupled_rewards(score2)

        # Sample 1 has Q=0, yet patch_reward must remain 1.0 (base=1, consistency=1)!
        self.assertFalse(parts1['all_correct'])
        self.assertEqual(parts1['patch_reward'], 1.0)
        self.assertEqual(parts1['per_assertion_credits'], [1.0, -0.5])
        self.assertEqual(parts2['patch_reward'], 0.0)

        samples = []
        for resp, parts in [(resp_good_patch_mixed_assert, parts1), (resp_bad_patch_good_assert, parts2)]:
            vis_ids = tok.encode_ids(resp)
            full_ids = vis_ids + [0]  # synthetic EOS
            bounds = byte_token_bounds(tok, vis_ids, resp)
            samples.append({
                'token_ids': full_ids,
                'visible_token_ids': vis_ids,
                'response': resp,
                'token_bounds': bounds,
                'reward_parts': parts,
            })

        weights, stats = build_group_token_weights(
            samples, advantage_mode='dr_grpo', local_assertion_strength=0.4, center_local_credit=True
        )
        self.assertTrue(stats['has_signal'])
        self.assertEqual(stats['decoupled_samples'], 2)

        # Verify patch tokens in Sample 1 get POSITIVE advantage (+0.5),
        # while patch tokens in Sample 2 get NEGATIVE advantage (-0.5).
        spans1 = locate_response_spans(resp_good_patch_mixed_assert)
        py_start1, py_end1 = spans1['python_block']
        self.assertGreater(weights[0][py_start1 + 5], 0.0)
        self.assertAlmostEqual(weights[0][py_start1 + 5], 0.5, places=6)

        spans2 = locate_response_spans(resp_bad_patch_good_assert)
        py_start2, _ = spans2['python_block']
        self.assertLess(weights[1][py_start2 + 5], 0.0)
        self.assertAlmostEqual(weights[1][py_start2 + 5], -0.5, places=6)

        # Within Sample 1's JSON block, centered credits [+0.75, -0.75] scaled by 0.4 give +0.3 vs -0.3 (diff=0.6)
        (_, a0_start, a0_end), (_, a1_start, a1_end) = spans1['assertions']
        w_good_assert = weights[0][a0_start + 2]
        w_wrong_assert = weights[0][a1_start + 2]
        self.assertGreater(w_good_assert, w_wrong_assert)
        self.assertAlmostEqual(w_good_assert - w_wrong_assert, 0.6, places=6)

    def test_v2_flat_group_has_zero_signal_and_differential_input_reward(self):
        tok = CharTokenizer()
        row = sample_task()
        resp_perfect = completion(
            ['assert add(2, 3) == 5', 'assert add(1, 4) == 5'],
            'def add(a, b):\n    return a + b\n',
        )
        # Wrong RHS on bug-triggering input add(2, 3) vs wrong RHS on non-triggering input add(5, 0)
        resp_diff_vs_useless = completion(
            ['assert add(2, 3) == 999', 'assert add(5, 0) == 999'],
            'def add(a, b):\n    return a + b\n',
        )
        with tempfile.TemporaryDirectory(prefix='p0-test-v2-') as tmp:
            executor = Executor(timeout=5.0, memory_mb=2048, work_dir=tmp)
            s_perf = evaluate_candidate(row, resp_perfect, executor, candidate_timeout_failure=True)
            s_mix = evaluate_candidate(row, resp_diff_vs_useless, executor, candidate_timeout_failure=True)
            diff_flags = differential_input_flags(
                row, ['assert add(2, 3) == 999', 'assert add(5, 0) == 999'], s_mix, executor, valid_assertion
            )

        self.assertEqual(diff_flags, [True, False])
        parts_mix = decoupled_rewards(s_mix, reward_mode='sceg_aware', diff_inputs=diff_flags)
        self.assertTrue(parts_mix['has_differential_input'])
        self.assertEqual(parts_mix['per_assertion_credits'], [0.5, -0.5])
        self.assertEqual(centered_local_credits([1.0, 1.0]), [0.0, 0.0])

        # Flat 2/2 perfect group must yield ZERO signal (no uncentered drift!).
        parts_perf = decoupled_rewards(s_perf, reward_mode='sceg_aware')
        vis_ids = tok.encode_ids(resp_perfect)
        sample_obj = {
            'token_ids': vis_ids + [0],
            'visible_token_ids': vis_ids,
            'response': resp_perfect,
            'token_bounds': byte_token_bounds(tok, vis_ids, resp_perfect),
            'reward_parts': parts_perf,
        }
        weights, stats = build_group_token_weights([sample_obj, dict(sample_obj)], center_local_credit=True)
        self.assertFalse(stats['has_signal'])
        self.assertTrue(all(w == 0.0 for row_w in weights for w in row_w))

    def test_dr_grpo_advantages_no_std_amplification(self):
        # Small reward difference [0.50, 0.52]: Dr.GRPO keeps tiny magnitude (+/-0.01),
        # whereas standard GRPO blows it up to +/-0.70.
        dr = dr_grpo_advantages([0.50, 0.52])
        std = compute_advantages([0.50, 0.52], mode='grpo')
        self.assertAlmostEqual(dr[1], 0.01, places=6)
        self.assertGreater(std[1], 0.5)
        self.assertEqual(dr_grpo_advantages([0.5, 0.5]), [0.0, 0.0])

    def test_dr_grpo_loss_fixed_denominator(self):
        try:
            import torch
        except ImportError:
            import math

            class MiniTensor:
                def __init__(self, data):
                    self.data = data

                def masked_fill(self, mask, val):
                    return MiniTensor([
                        [val if m else x for x, m in zip(row, mrow)]
                        for row, mrow in zip(self.data, mask.data)
                    ])

                def __invert__(self):
                    return MiniTensor([[not x for x in row] for row in self.data])

                def __sub__(self, other):
                    return MiniTensor([
                        [a - b for a, b in zip(r1, r2)]
                        for r1, r2 in zip(self.data, other.data)
                    ])

                def __mul__(self, other):
                    if isinstance(other, (int, float)):
                        if self.data and isinstance(self.data[0], list):
                            return MiniTensor([[x * other for x in row] for row in self.data])
                        return MiniTensor([x * other for x in self.data])
                    return MiniTensor([
                        [a * b for a, b in zip(r1, r2)]
                        for r1, r2 in zip(self.data, other.data)
                    ])

                __rmul__ = __mul__

                def __truediv__(self, other):
                    if isinstance(other, (int, float)):
                        return MiniTensor([x / other for x in self.data])
                    return MiniTensor([a / b for a, b in zip(self.data, other.data)])

                def __add__(self, other):
                    return MiniTensor([a + b for a, b in zip(self.data, other.data)])

                def __neg__(self):
                    return MiniTensor([-x for x in self.data])

                def expm1(self):
                    return MiniTensor([[math.expm1(x) for x in row] for row in self.data])

                def exp(self):
                    return MiniTensor([[math.exp(x) for x in row] for row in self.data])

                def detach(self):
                    return self

                def sum(self, dim=None):
                    if dim == 1:
                        return MiniTensor([sum(row) for row in self.data])
                    return MiniTensor(sum(self.data))

                def clamp_min(self, val):
                    return MiniTensor([max(val, x) for x in self.data])

                def __getitem__(self, idx):
                    return MiniTensor(self.data[idx])

                def item(self):
                    return float(self.data)

            actor = MiniTensor([[-1.0, -1.0, 0.0, 0.0], [-1.0, -1.0, -1.0, -1.0]])
            ref = MiniTensor([[-1.0, -1.0, 0.0, 0.0], [-1.0, -1.0, -1.0, -1.0]])
            weights = MiniTensor([[1.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
            keep = MiniTensor([[True, True, False, False], [True, True, True, True]])
        else:
            actor = torch.tensor([[-1.0, -1.0, 0.0, 0.0], [-1.0, -1.0, -1.0, -1.0]], requires_grad=True)
            ref = actor.detach().clone()
            weights = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
            keep = torch.tensor([[True, True, False, False], [True, True, True, True]])

        per_sample_fixed, mean_kl = dr_grpo_loss_terms(
            actor, ref, weights, keep, beta=0.02, max_completion_tokens=10, loss_norm='fixed'
        )
        self.assertAlmostEqual(per_sample_fixed[0].item(), -0.2, places=6)
        self.assertAlmostEqual(per_sample_fixed[1].item(), -0.2, places=6)
        self.assertAlmostEqual(mean_kl.sum().item(), 0.0, places=6)

        per_sample_seq, _ = dr_grpo_loss_terms(
            actor, ref, weights, keep, beta=0.02, max_completion_tokens=10, loss_norm='seq_mean'
        )
        self.assertAlmostEqual(per_sample_seq[0].item(), -1.0, places=6)
        self.assertAlmostEqual(per_sample_seq[1].item(), -0.5, places=6)


class BoundedTraceTests(unittest.TestCase):
    def test_strip_and_evaluate_traced_candidate(self):
        tok = CharTokenizer()
        row = sample_task()
        prompt_msgs = build_traced_prompt(row)
        self.assertIn('<trace>', prompt_msgs[0]['content'])

        body = completion(['assert add(2, 3) == 5'], 'def add(a, b):\n    return a + b\n')
        good_traced = '<trace>\nBug subtracts; add(2, 3) should be 5.\n</trace>\n' + body

        with tempfile.TemporaryDirectory(prefix='p0-test-trace-') as tmp:
            executor = Executor(timeout=5.0, memory_mb=2048, work_dir=tmp)
            score, info = evaluate_traced_candidate(
                row, good_traced, executor, evaluate_candidate,
                tokenizer=tok, max_trace_tokens=200, require_trace=True,
            )
            self.assertTrue(info['valid_trace'])
            self.assertTrue(info['has_trace'])
            self.assertFalse(info['trace_over_budget'])
            self.assertTrue(score['joint_success'])

            # Over-budget trace is flagged and penalized in trace_reward.
            _, over_info = evaluate_traced_candidate(
                row, good_traced, executor, evaluate_candidate,
                tokenizer=tok, max_trace_tokens=10, require_trace=True,
            )
            self.assertTrue(over_info['trace_over_budget'])
            parts_ok = decoupled_rewards(score, trace_over_budget=False)
            parts_over = decoupled_rewards(score, trace_over_budget=True)
            self.assertLess(parts_over['trace_reward'], parts_ok['trace_reward'])

            # Unclosed <trace> fails closed.
            bad_trace = '<trace> unclosed ' + body
            bad_score, bad_info = evaluate_traced_candidate(
                row, bad_trace, executor, evaluate_candidate,
            )
            self.assertFalse(bad_info['valid_trace'])
            self.assertEqual(bad_score['format'], 0.0)


class LeakFreeTTSVTests(unittest.TestCase):
    def test_oracle_fields_are_stripped_and_rejected(self):
        row = sample_task()
        pub = public_task_view(row)
        self.assertNotIn('ground_truth', pub)
        self.assertNotIn('test_code', pub)
        with self.assertRaises(RuntimeError):
            verify_draft_on_public_inputs(row, 'anything', None, parse_answer)

    def test_ttsv_revises_non_exposing_draft_and_short_circuits_verified_draft(self):
        row = sample_task()
        # Round 0: assertion add(5, 0) == 5 PASSES buggy_code (5 - 0 == 5) -> fails exposure check!
        draft_non_exposing = completion(
            ['assert add(5, 0) == 5'],
            'def add(a, b):\n    return a + b\n',
        )
        # Round 1: after feedback, model writes add(2, 3) == 5 which kills buggy_code & passes fix!
        draft_verified = completion(
            ['assert add(2, 3) == 5'],
            'def add(a, b):\n    return a + b\n',
        )

        calls = []

        def mock_gen(messages):
            calls.append(messages)
            return draft_non_exposing if len(calls) == 1 else draft_verified

        with tempfile.TemporaryDirectory(prefix='p0-test-ttsv-') as tmp:
            executor = Executor(timeout=5.0, memory_mb=2048, work_dir=tmp)
            result = run_ttsv(
                row,
                [{'role': 'user', 'content': 'Fix add.'}],
                mock_gen,
                executor,
                parse_answer,
                max_rounds=1,
            )
            self.assertEqual(len(calls), 2)
            self.assertFalse(result['initial_verified'])
            self.assertTrue(result['final_verified'])
            self.assertTrue(result['revised'])
            self.assertEqual(result['rounds_used'], 1)
            self.assertIn('None of your assertions failed on the faulty code', calls[1][-1]['content'])

            # Short-circuit check: verified initial draft should NOT invoke a second call.
            calls.clear()
            result_fast = run_ttsv(
                row,
                [{'role': 'user', 'content': 'Fix add.'}],
                lambda msgs: (calls.append(msgs) or draft_verified),
                executor,
                parse_answer,
                max_rounds=1,
            )
            self.assertEqual(len(calls), 1)
            self.assertTrue(result_fast['initial_verified'])
            self.assertFalse(result_fast['revised'])
            self.assertEqual(result_fast['rounds_used'], 0)

            # Paired report rendering check
            init_score = evaluate_candidate(row, draft_non_exposing, executor, candidate_timeout_failure=True)
            final_score = evaluate_candidate(row, draft_verified, executor, candidate_timeout_failure=True)
            md = render_comparison([{
                'id': row['id'],
                'rounds_used': 1,
                'revised': True,
                'grounded_count': 0,
                'pruned_count': 0,
                'initial_score': init_score,
                'final_score': final_score,
            }], 'unit', 1, True)
            self.assertIn('| 严格联合 | 0/1 | 1/1 | +1 | 1 / 0 |', md)

    def test_sceg_grounds_wrong_rhs_with_fixed_code_zero_extra_calls(self):
        row = sample_task()
        # Model picked a great bug-exposing input add(2, 3), wrote the right fix,
        # but miscalculated RHS as 999 instead of 5!
        draft_wrong_rhs = completion(
            ['assert add(2, 3) == 999'],
            'def add(a, b):\n    return a + b\n',
        )
        calls = []
        with tempfile.TemporaryDirectory(prefix='p0-test-sceg-') as tmp:
            executor = Executor(timeout=5.0, memory_mb=2048, work_dir=tmp)
            # Oracle-free guard check on apply_sceg
            with self.assertRaises(RuntimeError):
                apply_sceg(row, draft_wrong_rhs, executor, parse_answer, valid_assertion, completion)

            result = run_ttsv(
                row,
                [{'role': 'user', 'content': 'Fix add.'}],
                lambda msgs: (calls.append(msgs) or draft_wrong_rhs),
                executor,
                parse_answer,
                max_rounds=0,
                enable_sceg=True,
                valid_assertion_fn=valid_assertion,
                completion_fn=completion,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(result['rounds_used'], 0)
            self.assertEqual(result['grounded_count'], 1)
            self.assertTrue(result['final_verified'])
            s0 = evaluate_candidate(row, result['initial_response'], executor, candidate_timeout_failure=True)
            s1 = evaluate_candidate(row, result['final_response'], executor, candidate_timeout_failure=True)
            self.assertFalse(s0['joint_success'])
            self.assertTrue(s1['joint_success'])
            self.assertTrue(all(r['status'] == 'PASS' for r in s1['reference_statuses']))


class DryRunCLITests(unittest.TestCase):
    def test_train_and_eval_dry_run(self):
        self.assertEqual(train_main(['--dry-run', '--enable-trace']), 0)
        self.assertEqual(eval_main(['--dry-run', '--max-rounds', '1']), 0)


class ReviewRegressionTests(unittest.TestCase):
    def test_order_invariant_select_tasks_and_skip_guard(self):
        import json as _json
        rows = [
            {'case_id': f'{parent}:{variant}', 'dataset': 'mbpp', 'id': str(parent)}
            for parent in range(349)
            for variant in range(3)
        ]
        # Simulate a 48-case prefix -> 192-case prefix -> 349-case full vs 349-case continuation
        base48 = [r['case_id'] for r in select_tasks(rows, None, 48, seed=42)]
        with tempfile.TemporaryDirectory(prefix='p0-test-order-') as tmp:
            p48 = Path(tmp) / 'plan48.json'
            p48.write_text(_json.dumps({'selected_cases': base48}), encoding='utf-8')
            sel192 = [r['case_id'] for r in select_tasks(rows, p48, 192, seed=42)]
            sel349_from_48 = [r['case_id'] for r in select_tasks(rows, p48, 349, seed=42)]

            p192 = Path(tmp) / 'plan192.json'
            p192.write_text(_json.dumps({'selected_cases': sel192}), encoding='utf-8')
            sel349_from_192 = [r['case_id'] for r in select_tasks(rows, p192, 349, seed=42, min_prefix_cases=192)]

            # Exact 100% bit-for-bit match across all 349 positions (including 193..349!)
            self.assertEqual(sel349_from_48, sel349_from_192)
            self.assertEqual(len(set(sel349_from_192)), 349)

            # Passing 48-case prefix with min_prefix_cases=192 MUST fail closed!
            with self.assertRaises(RuntimeError):
                select_tasks(rows, p48, 349, seed=42, min_prefix_cases=192)

    def test_four_identical_mixed_responses_produce_zero_signal(self):
        tok = CharTokenizer()
        row = sample_task()
        resp_mixed = completion(
            ['assert add(2, 3) == 5', 'assert add(1, 1) == 99'],
            'def add(a, b):\n    return a + b\n',
        )
        with tempfile.TemporaryDirectory(prefix='p0-test-ident-') as tmp:
            executor = Executor(timeout=5.0, memory_mb=2048, work_dir=tmp)
            sc = evaluate_candidate(row, resp_mixed, executor, candidate_timeout_failure=True)
        parts = decoupled_rewards(sc, reward_mode='sceg_aware')
        vis_ids = tok.encode_ids(resp_mixed)
        item = {
            'token_ids': vis_ids + [0],
            'visible_token_ids': vis_ids,
            'response': resp_mixed,
            'token_bounds': byte_token_bounds(tok, vis_ids, resp_mixed),
            'reward_parts': parts,
        }
        weights, stats = build_group_token_weights([dict(item) for _ in range(4)], require_group_contrast=True)
        self.assertFalse(stats['has_signal'])
        self.assertTrue(all(w == 0.0 for row_w in weights for w in row_w))

    def test_disable_model_dropout(self):
        class DummyDropout:
            def __init__(self, p):
                self.p = p

        class DummyModel:
            def __init__(self):
                self._mods = [DummyDropout(0.05), DummyDropout(0.0), DummyDropout(0.1)]

            def modules(self):
                return self._mods

        m = DummyModel()
        n = disable_model_dropout(m)
        self.assertEqual(n, 2)
        self.assertTrue(all(mod.p == 0.0 for mod in m.modules()))

    def test_eval_plan_binding_and_conservative_metric(self):
        from aprkit.common import write_json

        with tempfile.TemporaryDirectory(prefix='p0-test-plan-') as tmp:
            out = Path(tmp) / 'eval_out'
            plan_a = {'adapter_files': {'a.safetensors': 'aaa'}, 'enable_sceg': True}
            plan_b = {'adapter_files': {'a.safetensors': 'bbb'}, 'enable_sceg': True}
            bind_eval_plan(out, plan_a, write_json)
            # Re-binding identical plan succeeds (resume-safe)
            bind_eval_plan(out, plan_a, write_json)
            # Re-binding different adapter hash MUST fail closed
            with self.assertRaises(RuntimeError):
                bind_eval_plan(out, plan_b, write_json)

        # Conservative metric must reject a patch that failed an original valid counterexample
        self.assertFalse(passes_initial_valid_tests({'valid_tests': ['assert add(2, 3) == 5'], 'consistency': 0.5}))
        self.assertTrue(passes_initial_valid_tests({'valid_tests': ['assert add(2, 3) == 5'], 'consistency': 1.0}))
        self.assertTrue(passes_initial_valid_tests({'valid_tests': [], 'consistency': 0.0}))


if __name__ == '__main__':
    unittest.main()
