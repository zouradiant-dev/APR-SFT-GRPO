"""Disposable restricted worker. Run only on dedicated data/experiment machines."""
import ast
import json
import math
import os
from pathlib import Path
import random
import sys
import time

# -I omits the script directory. Add only the trusted package, not the temp cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aprkit.task import check_code


def main():
    request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    response_path = Path(sys.argv[2])
    if os.name == 'posix':
        import resource
        limit = int(request.get('memory_mb', 2048)) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        cpu = max(1, int(request['timeout']) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    code = request['code']
    error = check_code(code)
    if error:
        response_path.write_text(json.dumps({'status': 'REJECTED', 'error': error}), encoding='utf-8')
        return
    try:
        program = compile(code, '<candidate>', 'exec')
    except Exception as exc:
        response_path.write_text(json.dumps({'status': 'REJECTED', 'error': str(exc)[:500]}), encoding='utf-8')
        return
    results = []
    started = time.monotonic()
    for check in request['checks']:
        try:
            if check_code(check):
                raise ValueError('unsupported test suite')
            random.seed(42)
            namespace = {'math': math, '__name__': '__candidate__'}
            exec(program, namespace)
            exec(compile(check, '<test>', 'exec'), namespace)
            results.append({'status': 'PASS'})
        except AssertionError:
            results.append({'status': 'ASSERT_FAIL'})
        except MemoryError:
            results.append({'status': 'INFRA_ERROR', 'error': 'memory limit'})
        except (ImportError, ModuleNotFoundError) as exc:
            results.append({'status': 'INFRA_ERROR', 'error': str(exc)[:500]})
        except Exception as exc:
            results.append({'status': 'PROGRAM_EXCEPTION', 'error': type(exc).__name__ + ': ' + str(exc)[:500]})
    response_path.write_text(json.dumps({'status': 'DONE', 'checks': results, 'seconds': time.monotonic() - started}), encoding='utf-8')


if __name__ == '__main__':
    main()
