import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from .common import ROOT, digest
from .task import check_code

SEMANTIC_FAILURES = {'ASSERT_FAIL', 'PROGRAM_EXCEPTION'}
EXECUTOR_VERSION = 'restricted-subprocess-v1'


def base_check(row):
    if row['dataset'] == 'human_eval':
        return row['test_code'] + '\ncheck(' + row['entry_point'] + ')\n'
    return row['test_code']


class Executor:
    def __init__(self, timeout=5.0, memory_mb=2048, python=None, work_dir=None):
        self.timeout = float(timeout)
        self.memory_mb = int(memory_mb)
        self.python = python or sys.executable
        self.work_dir = Path(work_dir) if work_dir else ROOT / '.execution'
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        self.lock = threading.Lock()

    def run(self, row, code, checks):
        checks = list(checks)
        key = digest([EXECUTOR_VERSION, self.python, self.timeout, self.memory_mb, row['dataset'], row['id'], code, checks])
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        if check_code(code):
            results = [{'status': 'REJECTED', 'error': check_code(code)} for _ in checks]
        else:
            with tempfile.TemporaryDirectory(prefix='apr-', dir=self.work_dir) as temporary:
                temporary = Path(temporary)
                request, response = temporary / 'request.json', temporary / 'response.json'
                request.write_text(json.dumps({'code': code, 'checks': checks, 'timeout': self.timeout, 'memory_mb': self.memory_mb}), encoding='utf-8')
                # Do not pass API keys or general project environment into candidates.
                environment = {key: os.environ[key] for key in ('PATH', 'SystemRoot', 'WINDIR', 'TEMP', 'TMP', 'LANG') if key in os.environ}
                environment.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
                try:
                    process = subprocess.run(
                        [self.python, '-I', '-B', str(ROOT / 'aprkit/worker.py'), str(request), str(response)],
                        cwd=temporary, env=environment, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, timeout=self.timeout,
                    )
                    if process.returncode != 0 or not response.exists():
                        results = [{'status': 'INFRA_ERROR', 'error': 'worker failed: ' + str(process.returncode)} for _ in checks]
                    else:
                        payload = json.loads(response.read_text(encoding='utf-8'))
                        results = payload.get('checks') or [{'status': payload.get('status', 'INFRA_ERROR'), 'error': payload.get('error', '')} for _ in checks]
                except subprocess.TimeoutExpired:
                    results = [{'status': 'TIMEOUT'} for _ in checks]
                except (OSError, ValueError) as exc:
                    results = [{'status': 'INFRA_ERROR', 'error': str(exc)[:500]} for _ in checks]
        if len(results) != len(checks):
            results = [{'status': 'INFRA_ERROR', 'error': 'incorrect worker response size'} for _ in checks]
        with self.lock:
            if len(self.cache) >= 2048:
                self.cache.clear()
            self.cache[key] = results
        return results

    def base(self, row, code):
        return self.run(row, code, [base_check(row)])[0]
