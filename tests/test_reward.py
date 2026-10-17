"""Reward boundary, signature gaming and relative preference regressions."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from input_coverage_reward import parts,input_signature,diversity
from aprkit.task import parse_answer,completion
from aprkit.reward_candidates import group_advantages

CODE='def f(x, y=0, *, z=1):\n    return x\n'


def candidate(tests,refs=None,bugs=None,base=1.,code=CODE):
    response=completion(tests,code);parsed=parse_answer(response,'f')
    assert parsed['valid'];tests=parsed['tests']
    refs=refs or ['PASS']*len(tests);bugs=bugs or ['ASSERT_FAIL']*len(tests)
    assert len(tests)==len(refs)==len(bugs)
    valid=[t for t,a,b in zip(tests,refs,bugs) if a=='PASS' and b in ('ASSERT_FAIL','PROGRAM_EXCEPTION')]
    consistency=1. if valid else 0.;test=len(valid)/len(tests)
    value={'format':1.,'base':base,'test':test,'consistency':consistency,'infra_error':False,
           'joint_success':bool(base and valid),'reward':.1+.6*base+.2*test+.1*consistency,
           'reference_statuses':[{'status':s} for s in refs],'bug_statuses':[{'status':s} for s in bugs],
           'fixed_statuses':[{'status':'PASS'} for t in valid],'base_status':{'status':'PASS' if base else 'ASSERT_FAIL'},
           'valid_tests':valid}
    return value,response


def score(tests,**kwargs):
    raw,response=candidate(tests,**kwargs)
    return parts(raw,response,'f',kwargs.get('code',CODE))


class RewardTests(unittest.TestCase):
    def test_one_two_three_distinct_inputs_bonus_bound_and_no_minimum_count_gate(self):
        self.assertEqual([score([f'assert f({i}) == {i}' for i in range(n)])['reward'] for n in [1,2,3]], [1.,1.05,1.1])
        self.assertEqual(score(['assert f([]) == []'])['reward'],1.)

    def test_wrong_extra_assertion_never_gets_reward_even_with_three_distinct_inputs(self):
        v=score(['assert f(1) == 1','assert f(2) == 2','assert f(3) == 3'],refs=['PASS','ASSERT_FAIL','PASS'])
        self.assertFalse(v['quality_gate']);self.assertTrue(v['counterexample_gate'])
        self.assertEqual(v['reward'],0.);self.assertEqual(v['input_coverage_bonus'],0.)

    def test_no_bugkill_or_timeout_never_gets_bonus(self):
        for status in ['PASS','TIMEOUT','REJECTED']:
            v=score(['assert f(1) == 1','assert f(2) == 2','assert f(3) == 3'],bugs=[status]*3)
            self.assertEqual(v['reward'],0.);self.assertEqual(v['input_coverage_bonus'],0.)

    def test_exact_duplicate_and_changed_RHS_do_not_add_input_coverage(self):
        v=score(['assert f(1) == 1']*3);self.assertEqual(v['assertion_count'],1);self.assertEqual(v['reward'],1.)
        # Synthetic reference-PASS labels isolate the signature rule; no program executes.
        v=score(['assert f(1) == 1','assert f(1) != 2','assert f(1) < 3'])
        self.assertEqual(v['distinct_literal_inputs'],1);self.assertEqual(v['reward'],1.)

    def test_keyword_positional_default_and_quote_variants_share_signature(self):
        variants=['assert f(1) == 1','assert f(x=1) == 1','assert f(1, y=0, z=1) == 1']
        signatures=[input_signature(t,'f',CODE) for t in variants]
        self.assertIsNotNone(signatures[0]);self.assertEqual(len(set(signatures)),1)
        self.assertEqual(score(variants)['reward'],1.)
        self.assertEqual(input_signature("assert f('a') == 'a'",'f',CODE),input_signature('assert f("a") == "a"','f',CODE))

    def test_set_order_zero_representation_and_parameter_binding(self):
        self.assertEqual(input_signature('assert f({1, 2}) == {1, 2}','f',CODE),input_signature('assert f({2, 1}) == {2, 1}','f',CODE))
        self.assertEqual(input_signature('assert f(-0) == 0','f',CODE),input_signature('assert f(0) == 0','f',CODE))
        self.assertNotEqual(input_signature('assert f([1]) == [1]','f',CODE),input_signature('assert f((1,)) == (1,)','f',CODE))
        self.assertEqual(diversity(['assert f(1, 0) == 1','assert f(y=0, x=1) == 1'],'f',CODE)['input_diversity'],0.)

    def test_nonliteral_or_multiple_calls_do_not_pad_diversity(self):
        self.assertIsNone(input_signature('assert f(list(range(2))) == [0, 1]','f',CODE))
        self.assertIsNone(input_signature('assert f(1) == f(2)','f',CODE))
        self.assertIsNone(input_signature('assert f(1e999) == 1e999','f',CODE))
        self.assertIsNone(input_signature('assert f(1) == 1','f','def f(*args):\n    return 1\n'))

    def test_bonus_cannot_make_failed_repair_outrank_strict_single_success(self):
        v=score(['assert f(1) == 1','assert f(2) == 2','assert f(3) == 3'],base=0.)
        self.assertAlmostEqual(v['reward'],.2)
        self.assertLess(v['reward'],score(['assert f(1) == 1'])['reward'])

    def test_relative_advantage_preference_changes_without_rewarding_bad_candidates(self):
        old=group_advantages([0.,1.,1.,0.]);new=group_advantages([0.,1.1,1.,0.])
        self.assertGreater(new[1],new[2]);self.assertLess(new[2],old[2]);self.assertLess(new[0],0.)

    def test_tampered_trace_or_infrastructure_is_rejected(self):
        raw,response=candidate(['assert f(1) == 1']);bad=copy.deepcopy(raw);bad['valid_tests']=['assert f(2) == 2']
        with self.assertRaises(ValueError):parts(bad,response,'f',CODE)
        raw['infra_error']=True
        with self.assertRaises(ValueError):parts(raw,response,'f',CODE)


if __name__=='__main__':unittest.main(verbosity=2)
