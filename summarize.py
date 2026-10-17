"""Recount public development metrics with the Python standard library only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
ROUTES = {'sft30':'test_sft3_30','grpo4':'input_coverage_grpo50','grpo8':'input_coverage_grpo8_50',
          'hybrid':'grpo8_replay50','supervision_only':'supervision_only50'}


def recount(path):
    groups = defaultdict(list)
    with Path(path).open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for name in ['joint_success','strict_success','repair_pass','format_valid','all_reference_pass','has_valid_counterexample']:
            if row[name] not in ('0','1'):
                raise ValueError('Nonbinary public label')
        if int(row['strict_success'])>int(row['joint_success']):
            raise ValueError('Strict success cannot exceed primary success')
        groups[(row['cohort'],row['route'],int(row['seed']))].append(row)
    result = {}
    for cohort,n in [('dev100',100),('reserved52',52)]:
        result[cohort] = {}
        shared = None
        for route in ROUTES:
            by_seed = []
            for seed in [46,47,48]:
                values = groups[(cohort,route,seed)]
                tasks = {(r['dataset'],r['task_id']) for r in values}
                cases = {r['case_id'] for r in values}
                if len(values)!=n or len(tasks)!=n or len(cases)!=n:
                    raise ValueError('Incomplete or duplicate cohort')
                if shared is None:
                    shared = (tasks,cases)
                if shared != (tasks,cases):
                    raise ValueError('Routes/seeds use different tasks')
                by_seed.append({'seed':seed,'joint_count':sum(int(v['joint_success']) for v in values),
                                'strict_count':sum(int(v['strict_success']) for v in values),'records':n})
            result[cohort][route] = {'per_seed':by_seed,
                'joint_success':sum(v['joint_count'] for v in by_seed)/(n*3),
                'strict_success':sum(v['strict_count'] for v in by_seed)/(n*3)}
    if len(rows)!=2280 or len(groups)!=30:
        raise ValueError('Unexpected result-table scope')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'results/per_task_metrics.csv')
    p.add_argument('--check', action='store_true', help='Verify against the released historical summary')
    args = p.parse_args()
    result = recount(args.input)
    if args.check:
        expected = json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))
        for cohort,routes in result.items():
            for route,metric in routes.items():
                old = expected['datasets'][cohort]['pooled'][ROUTES[route]]
                if abs(metric['joint_success']-old['joint_success'])>1e-12 or abs(metric['strict_success']-old['strict_joint_success'])>1e-12:
                    raise ValueError('Published summary differs from per-task labels')
    print('| Cohort | Route | Joint success | Strict success |')
    print('|---|---|---:|---:|')
    for cohort,routes in result.items():
        for route,metric in routes.items():
            print(f'| {cohort} | {route} | {100*metric["joint_success"]:.2f}% | {100*metric["strict_success"]:.2f}% |')
    if args.check:
        print('\nVerified: 2,280 per-task labels, 30 model/cohort groups; no model or task program executed.')


if __name__=='__main__':
    main()
