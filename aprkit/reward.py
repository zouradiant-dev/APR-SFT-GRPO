import json
from pathlib import Path

from .execution import SEMANTIC_FAILURES
from .task import parse_answer

REWARD_PROTOCOL = 'generated-test-timeout-v2'
CANDIDATE_TIMEOUT_PROTOCOL = 'candidate-timeout-failure-v3'

WEIGHTS = {'format': 0.1, 'base': 0.6, 'test': 0.2, 'consistency': 0.1}


def evaluate_candidate(row, text, executor, *, candidate_timeout_failure=False):
    parsed = parse_answer(text, row['entry_point'])
    output = {'case_id': row['case_id'], 'dataset': row['dataset'], 'id': row['id'], 'format': 0.0, 'base': 0.0, 'test': 0.0, 'consistency': 0.0, 'reward': 0.0, 'joint_success': False, 'infra_error': False, 'reward_protocol': CANDIDATE_TIMEOUT_PROTOCOL if candidate_timeout_failure else REWARD_PROTOCOL}
    if not parsed['valid']:
        output['format_error'] = parsed['error']
        return output
    output['format'] = 1.0
    tests, code = parsed['tests'], parsed['code']
    base = executor.base(row, code)
    reference = executor.run(row, row['ground_truth'], tests)
    bug = executor.run(row, row['buggy_code'], tests)
    valid = [a['status'] == 'PASS' and b['status'] in SEMANTIC_FAILURES for a, b in zip(reference, bug)]
    effective_tests = [test for test, keep in zip(tests, valid) if keep]
    fixed = executor.run(row, code, effective_tests) if effective_tests else []
    # Generated assertions can request infeasible or out-of-domain inputs.
    # A timeout against reference/bug makes the assertion invalid; it is never
    # a semantic bug kill. Preserve fail-closed behavior for worker faults and
    # base/fixed-code timeouts. The batch executor conservatively invalidates
    # the whole generated-test batch when one assertion exhausts its budget.
    output['generated_test_timeouts'] = {
        'reference': sum(r['status'] == 'TIMEOUT' for r in reference),
        'bug': sum(r['status'] == 'TIMEOUT' for r in bug),
    }
    results = [base] + reference + bug + fixed
    output['infra_error'] = (
        any(r['status'] == 'INFRA_ERROR' for r in results)
        or (not candidate_timeout_failure and any(r['status'] == 'TIMEOUT' for r in [base] + fixed))
    )
    if candidate_timeout_failure:
        # A candidate's original-suite/fixed-test timeout is a failed repair.
        # Reference/bug timeouts remain invalid tests, never semantic bug kills.
        # Genuine worker INFRA_ERROR remains fatal in every branch.
        output['candidate_timeouts'] = {
            'base': int(base['status'] == 'TIMEOUT'),
            'fixed': sum(r['status'] == 'TIMEOUT' for r in fixed),
        }
    output['base'] = float(base['status'] == 'PASS')
    output['test'] = sum(valid) / len(tests)
    output['consistency'] = sum(r['status'] == 'PASS' for r in fixed) / len(fixed) if fixed else 0.0
    output['joint_success'] = output['base'] == 1 and bool(fixed) and output['consistency'] == 1 and not output['infra_error']
    output['reward'] = sum(WEIGHTS[name] * output[name] for name in WEIGHTS) if not output['infra_error'] else None
    output.update({'base_status': base, 'reference_statuses': reference, 'bug_statuses': bug, 'fixed_statuses': fixed, 'valid_tests': effective_tests})
    return output


class JointReward:
    def __init__(self, executor, log_file, run_id):
        self.executor, self.log_file, self.run_id = executor, Path(log_file), run_id
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.call_index = 0
        # TRL uses __name__ for a custom callable's metric label.
        self.__name__ = 'joint_execution_reward'

    def __call__(self, completions, **kwargs):
        scores = []
        self.call_index += 1
        for index, response in enumerate(completions):
            text = response[0]['content'] if isinstance(response, list) else response
            row = {name: kwargs[name][index] for name in ('case_id', 'dataset', 'id', 'question', 'entry_point', 'ground_truth', 'buggy_code', 'test_code')}
            result = evaluate_candidate(row, text, self.executor)
            result.update({'run_id': self.run_id, 'reward_call': self.call_index, 'candidate_index': index, 'response': text})
            with self.log_file.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            if result['infra_error']:
                raise RuntimeError('Execution infrastructure error or timeout; stop to fix executor settings: ' + row['case_id'])
            scores.append(result['reward'])
        return scores
