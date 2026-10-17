"""Reward requires reference-correct tests AND at least one real bug kill."""
from quality_reward import parts as checked_quality_parts

VERSION='reference-pass-and-counterexample-coverage-v1'
POLICY='reference_counterexample_gate_v1'
FORMULA='Q * V * [0.75J + 0.25(0.1F + 0.6B + 0.2V + 0.1C)]'


def parts(value):
    checked=checked_quality_parts(value)
    counterexample=bool(value.get('valid_tests'))
    eligible=checked['quality_gate'] and counterexample
    return {'quality_gate':checked['quality_gate'],'counterexample_gate':counterexample,
            'coverage_reward':checked['coverage_reward'],
            'reward':checked['coverage_reward'] if eligible else 0.}


def score(value):return parts(value)['reward']
