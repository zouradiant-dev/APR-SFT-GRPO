"""Saved execution trace identity checks, extracted without cloud orchestration."""
import hashlib

def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class TraceExecutor:
    def __init__(self, executor):
        self.executor, self.trace = executor, []

    def run(self, row, code, checks):
        checks = list(checks)
        values = self.executor.run(row, code, checks)
        self.trace.append({'code_sha256': hashlib.sha256(code.encode()).hexdigest(), 'checks': checks, 'results': values})
        require(len(values) == len(checks) and all(r['status'] in ('PASS', 'ASSERT_FAIL', 'PROGRAM_EXCEPTION', 'TIMEOUT', 'REJECTED') for r in values),
                'Execution infrastructure fault')
        return values

    def base(self, row, code):
        from aprkit.execution import base_check
        return self.run(row, code, [base_check(row)])[0]


class Replay:
    def __init__(self, trace):
        self.trace, self.index = trace, 0

    def run(self, row, code, checks):
        require(self.index < len(self.trace), 'Missing saved execution trace')
        item = self.trace[self.index]
        self.index += 1
        require(item['code_sha256'] == hashlib.sha256(code.encode()).hexdigest() and item['checks'] == list(checks), 'Trace code/assertion identity differs')
        require(len(item['results']) == len(item['checks']) and all(r['status'] in ('PASS', 'ASSERT_FAIL', 'PROGRAM_EXCEPTION', 'TIMEOUT', 'REJECTED') for r in item['results']), 'Trace status differs')
        return item['results']

    def base(self, row, code):
        from aprkit.execution import base_check
        return self.run(row, code, [base_check(row)])[0]
