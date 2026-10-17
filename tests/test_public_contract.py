"""Result, data and configuration contracts; no GPU or candidate execution."""
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset_io import load_tasks
from train import read_settings
from summarize import recount, ROUTES
from anchor_loss import schedule
from aprkit.reward import evaluate_candidate
from aprkit.task import completion


class ReleaseResultsTests(unittest.TestCase):
    def test_labels_reproduce_every_published_primary_and_strict_result(self):
        actual = recount(ROOT/'results/per_task_metrics.csv')
        expected = json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))
        for cohort, routes in actual.items():
            for route, value in routes.items():
                old = expected['datasets'][cohort]['pooled'][ROUTES[route]]
                self.assertAlmostEqual(value['joint_success'],old['joint_success'])
                self.assertAlmostEqual(value['strict_success'],old['strict_joint_success'])
                for seed in value['per_seed']:
                    original = expected['datasets'][cohort]['per_seed'][str(seed['seed'])][ROUTES[route]]
                    self.assertEqual(seed['joint_count'],original['joint_successes'])
                    self.assertEqual(seed['strict_count'],original['strict_count'])

    def test_original_task_sets_are_disjoint_and_match_documented_mix(self):
        manifest=json.loads((ROOT/'data/task_manifest.json').read_text(encoding='utf-8'))
        expected={'train48':{'mbpp':42,'human_eval':6},'dev100':{'mbpp':70,'human_eval':30},
                  'reserved52':{'mbpp':47,'human_eval':5}}
        groups={}
        for name, rows in manifest.items():
            groups[name]={(r['dataset'],r['task_id']) for r in rows}
            self.assertEqual(len(groups[name]),len(rows))
            self.assertEqual(dict(Counter(r['dataset'] for r in rows)),expected[name])
        names=list(groups)
        for i, a in enumerate(names):
            for b in names[i+1:]:
                self.assertFalse(groups[a]&groups[b])

    def test_all_five_routes_keep_fixed_endpoint_and_candidate_budget(self):
        for name in ROUTES:
            config=read_settings(ROOT/f'configs/{name}.json',47)
            self.assertEqual(config['training']['seed'],47)
            self.assertEqual(config['training']['max_steps'],30 if name=='sft30' else 50)
        config=read_settings(ROOT/'configs/grpo8.json',46)
        config['training']['num_generations']=4
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.json';path.write_text(json.dumps(config),encoding='utf-8')
            with self.assertRaises(ValueError):read_settings(path,46)

    def test_supervised_arms_share_deterministic_order_and_400_exposures(self):
        for seed in [46,47,48]:
            a=schedule(seed);b=schedule(seed)
            self.assertEqual(a,b);self.assertEqual(len(a),400)
            self.assertEqual(set(a),set(range(48)))
            for start in range(0,384,48):
                self.assertEqual(set(a[start:start+48]),set(range(48)))
        self.assertNotEqual(schedule(46),schedule(47))


class DataAndScoringTests(unittest.TestCase):
    def setUp(self):
        self.row={'dataset':'mbpp','id':'synthetic/0','question':'Return the supplied integer.',
                  'entry_point':'f','ground_truth':'def f(x):\n    return x\n',
                  'buggy_code':'def f(x):\n    return 0\n','test_code':'assert f(2) == 2',
                  'gold_tests':['assert f(1) == 1'],
                  'supervised_tests':['assert f(1) == 1','assert f(2) == 2','assert f(3) == 3']}

    def task_file(self,d,rows):
        path=Path(d)/'tasks.jsonl'
        path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
        return path

    def test_reject_duplicate_parent_wrong_case_id_and_missing_supervision(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.task_file(d,[self.row]);rows=load_tasks(path,expected_size=1,supervised=True)
            self.assertEqual(len(rows),1)
            with self.assertRaises(ValueError):load_tasks(path,expected_size=48)
            duplicate=dict(self.row,buggy_code='def f(x):\n    return 1\n')
            with self.assertRaises(ValueError):load_tasks(self.task_file(d,[self.row,duplicate]))
            with self.assertRaises(ValueError):load_tasks(self.task_file(d,[dict(self.row,case_id='wrong')]))
            with self.assertRaises(ValueError):load_tasks(self.task_file(d,[dict(self.row,supervised_tests=[])]),supervised=True)

    def test_reference_or_bug_timeout_never_is_a_counterexample(self):
        # Scripted labels only: no program or subprocess is ever executed.
        row=dict(self.row,case_id='synthetic')
        answer=completion(['assert f(1) == 1'],self.row['ground_truth'])
        class Scripted:
            def __init__(self,ref,bug):self.ref=ref;self.bug=bug
            def base(self,*unused):return {'status':'PASS'}
            def run(self,row,code,tests):
                status=self.ref if code==row['ground_truth'] else self.bug
                return [{'status':status} for _ in tests]
        for ref,bug in [('TIMEOUT','ASSERT_FAIL'),('PASS','TIMEOUT')]:
            v=evaluate_candidate(row,answer,Scripted(ref,bug),candidate_timeout_failure=True)
            self.assertFalse(v['joint_success']);self.assertFalse(v['valid_tests']);self.assertFalse(v['infra_error'])
        v=evaluate_candidate(row,answer,Scripted('INFRA_ERROR','ASSERT_FAIL'),candidate_timeout_failure=True)
        self.assertTrue(v['infra_error']);self.assertIsNone(v['reward'])


if __name__=='__main__':unittest.main()
