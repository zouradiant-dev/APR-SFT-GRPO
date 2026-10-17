"""Opt-in training reward candidate; does not change archived evaluation or weights."""
import math
from aprkit.reward_candidates import components

VERSION = 'all-reference-pass-coverage-v1'
POLICY = 'reference_quality_gate_v1'
FORMULA = 'Q * [0.75J + 0.25(0.1F + 0.6B + 0.2V + 0.1C)]'
FRACTION_VERSION = 'reference-pass-fraction-coverage-v1'
FRACTION_FORMULA = 'reference_PASS_fraction * [0.75J + 0.25(0.1F + 0.6B + 0.2V + 0.1C)]'
STATUSES = {'PASS', 'ASSERT_FAIL', 'PROGRAM_EXCEPTION', 'TIMEOUT', 'REJECTED'}


def parts(value):
    _, joint, tests = components(value)
    coverage = .75 * joint + .25 * (.1 * value['format'] + .6 * value['base'] + .2 * bool(tests) + .1 * value['consistency'])
    if not value['format']:
        return {'quality_gate': False, 'coverage_reward': coverage, 'reward': 0.0}
    refs, bugs, fixed = (value[k] for k in ['reference_statuses', 'bug_statuses', 'fixed_statuses'])
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 3 or not isinstance(bugs, list)
            or len(bugs) != len(refs) or not isinstance(fixed, list)
            or any(r.get('status') not in STATUSES for r in refs + bugs + fixed)
            or value['base_status'].get('status') not in STATUSES):
        raise ValueError('Complete supported oracle metadata required')
    keep = [a['status'] == 'PASS' and b['status'] in ('ASSERT_FAIL', 'PROGRAM_EXCEPTION') for a, b in zip(refs, bugs)]
    if (len(tests) != sum(keep) or len(fixed) != len(tests)
            or not math.isclose(value['test'], sum(keep)/len(refs), abs_tol=1e-9)
            or value['base'] != float(value['base_status']['status'] == 'PASS')
            or not math.isclose(value['consistency'], sum(r['status']=='PASS' for r in fixed)/len(fixed) if fixed else 0, abs_tol=1e-9)):
        raise ValueError('Oracle scoring relations differ')
    quality = all(r['status'] == 'PASS' for r in refs)
    return {'quality_gate': quality, 'coverage_reward': coverage, 'reward': coverage if quality else 0.0}


def score(value):
    return parts(value)['reward']


def fraction_parts(value):
    checked = parts(value)
    fraction = (sum(r['status']=='PASS' for r in value['reference_statuses'])/len(value['reference_statuses'])
                if value['format'] else 0.)
    return {'quality_fraction': fraction, 'coverage_reward': checked['coverage_reward'],
            'reward': fraction * checked['coverage_reward']}


def score_fraction(value):
    return fraction_parts(value)['reward']
