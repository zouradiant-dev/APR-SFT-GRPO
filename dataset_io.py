"""Validate caller-supplied task rows without running their programs."""
from aprkit.common import read_jsonl
from aprkit.task import normalize, parse_answer, completion


def load_tasks(path, expected_size=None, supervised=False):
    rows = []
    for source in read_jsonl(path):
        row = normalize(source)
        if source.get('case_id', row['case_id']) != row['case_id']:
            raise ValueError('Task case_id differs from its content digest')
        if supervised:
            tests = row.get('supervised_tests')
            if not isinstance(tests, list) or len(tests) != 3:
                raise ValueError('SFT/replay expects three reviewed assertions per training task')
            if not parse_answer(completion(tests, row['ground_truth']), row['entry_point'])['valid']:
                raise ValueError('Invalid supervised answer structure')
        rows.append(row)
    if not rows or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Tasks must be nonempty and have unique case IDs')
    if len({(r['dataset'], str(r['id'])) for r in rows}) != len(rows):
        raise ValueError('Expected one faulty variant per original task')
    if expected_size is not None and len(rows) != expected_size:
        raise ValueError('Task count differs from the configured protocol')
    return rows
