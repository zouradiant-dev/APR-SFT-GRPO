import ast
import copy
import json
import math
import re

from .common import digest

FENCE = chr(96) * 3
MAX_TESTS = 3
ALLOWED_IMPORTS = {
    'typing', 'math', 'collections', 'itertools', 'functools', 'operator', 'heapq',
    're', 'string', 'copy', 'bisect', 'cmath', 'random', 'hashlib', 'numpy',
    'fractions', 'decimal', 'statistics',
}
FORBIDDEN_NAMES = {
    'open', 'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint',
    'globals', 'locals', 'vars', 'getattr', 'setattr', 'delattr', 'dir',
    'help', 'exit', 'quit', 'SystemExit', 'memoryview',
}
FORBIDDEN_ATTRIBUTES = {
    'load', 'loads', 'save', 'savez', 'savez_compressed', 'loadtxt', 'savetxt',
    'fromfile', 'tofile', 'memmap', 'ctypes', 'f2py', 'testing', 'system',
    'popen', 'spawn', 'fork', 'read', 'write', 'read_text', 'write_text',
    'read_bytes', 'write_bytes',
}
SAFE_TEST_FUNCTIONS = {
    'abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int', 'len',
    'list', 'max', 'min', 'range', 'reversed', 'round', 'set', 'sorted',
    'str', 'sum', 'tuple', 'zip',
}
SAFE_TEST_ATTRIBUTES = {'isclose', 'isnan', 'isinf', 'sqrt', 'fabs', 'inf', 'nan', 'pi', 'e'}


def check_code(code):
    """A defense in depth filter, NOT an OS security sandbox."""
    if not isinstance(code, str) or not code.strip():
        return 'empty code'
    if len(code) > 100_000:
        return 'code too large'
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return 'invalid Python'
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split('.')[0] not in ALLOWED_IMPORTS for alias in node.names):
                return 'unsupported import'
        if isinstance(node, ast.ImportFrom):
            if node.level or not node.module or node.module.split('.')[0] not in ALLOWED_IMPORTS:
                return 'unsupported import'
            if any(alias.name.startswith('_') or alias.name == '*' for alias in node.names):
                return 'unsupported imported name'
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith('__')):
            return 'unsupported name'
        if isinstance(node, ast.Attribute):
            if node.attr.startswith('_') or node.attr in FORBIDDEN_ATTRIBUTES:
                return 'unsupported attribute'
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return 'global namespace mutation'
    return ''


def infer_entry_point(row):
    if row.get('entry_point'):
        return row['entry_point']
    try:
        tests = ast.parse(row['test_code'])
        for node in ast.walk(tests):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'assertion':
                if node.args and isinstance(node.args[0], ast.Call) and isinstance(node.args[0].func, ast.Name):
                    return node.args[0].func.id
        functions = [n.name for n in ast.parse(row['ground_truth']).body if isinstance(n, ast.FunctionDef)]
        if len(functions) == 1:
            return functions[0]
    except (SyntaxError, ValueError):
        pass
    raise ValueError('cannot infer entry point: ' + str(row.get('id')))


def normalize(row):
    result = dict(row)
    if result.get('dataset') not in ('human_eval', 'mbpp'):
        raise ValueError('first release supports HumanEval and MBPP only')
    for field in ('question', 'test_code', 'ground_truth', 'buggy_code'):
        if not isinstance(result.get(field), str):
            raise ValueError('missing text field: ' + field)
    result['difficulty'] = str(result.get('difficulty', ''))
    result['test_inputs'] = result.get('test_inputs', [])
    result['test_outputs'] = result.get('test_outputs', [])
    result['entry_point'] = infer_entry_point(result)
    result['case_id'] = digest([result['dataset'], str(result['id']), result['buggy_code']])
    result['schema_version'] = 'apr-single-gpu-v1'
    return result


def prompt(row):
    return [{
        'role': 'user',
        'content': (
            'Fix the Python function according to the specification. First write 1 to 3 '
            'assertions that pass a correct implementation and expose the faulty behavior. '
            'Then write the complete fixed Python code. Use exactly one JSON fenced block '
            'containing a nonempty list of assertion strings, followed by exactly one Python '
            'fenced block. Do not add other blocks or reasoning tags. Assertions may call '
            'the entry function and Python builtins; math.isclose is available for floats.\n\n'
            'Specification:\n' + row['question'] + '\n\nEntry point: ' + row['entry_point']
            + '\n\nFaulty code:\n' + FENCE + 'python\n' + row['buggy_code'] + '\n' + FENCE
        ),
    }]


def completion(tests, code):
    return FENCE + 'json\n' + json.dumps(tests, ensure_ascii=False) + '\n' + FENCE + '\n' + FENCE + 'python\n' + code.rstrip() + '\n' + FENCE


def valid_assertion(test, entry_point):
    if not isinstance(test, str) or len(test) > 5000:
        return False
    try:
        tree = ast.parse(test)
    except (SyntaxError, ValueError, RecursionError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return False
    entry_called = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in SAFE_TEST_FUNCTIONS | {entry_point, 'math'}:
                return False
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.value.id != 'math' or node.attr not in SAFE_TEST_ATTRIBUTES:
                return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id == entry_point:
                    entry_called = True
                elif node.func.id not in SAFE_TEST_FUNCTIONS:
                    return False
            elif not isinstance(node.func, ast.Attribute):
                return False
        if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return False
    return entry_called


def parse_answer(text, entry_point):
    pattern = re.compile(re.escape(FENCE) + r'(json|python)[ \t]*\r?\n(.*?)' + re.escape(FENCE), re.DOTALL)
    matches = list(pattern.finditer(text))
    if len(matches) != 2 or [m.group(1) for m in matches] != ['json', 'python']:
        return {'valid': False, 'error': 'expected JSON then Python blocks'}
    outside = pattern.sub('', text).strip()
    if outside or text.count(FENCE) != 4:
        return {'valid': False, 'error': 'unexpected surrounding text or fences'}
    try:
        tests = json.loads(matches[0].group(2))
    except (json.JSONDecodeError, RecursionError):
        return {'valid': False, 'error': 'invalid JSON'}
    code = matches[1].group(2).strip()
    if not isinstance(tests, list) or not 1 <= len(tests) <= MAX_TESTS:
        return {'valid': False, 'error': 'tests must be a list of 1 to 3 assertions'}
    if any(not valid_assertion(test, entry_point) for test in tests):
        return {'valid': False, 'error': 'unsupported assertion'}
    error = check_code(code)
    if error:
        return {'valid': False, 'error': error}
    tests = list(dict.fromkeys(ast.unparse(ast.parse(test)) for test in tests))
    return {'valid': True, 'tests': tests, 'code': code}


class ReplaceCandidate(ast.NodeTransformer):
    def __init__(self, entry):
        self.entry = entry

    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id=self.entry, ctx=node.ctx), node) if node.id == 'candidate' else node


def _literal(node):
    if isinstance(node, ast.Name) and node.id == 'inf':
        return math.inf
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_literal(n) for n in node.elts]
        return values if isinstance(node, ast.List) else tuple(values)
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def _expression(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'float(' + repr(str(value)) + ')'
    if isinstance(value, list):
        return '[' + ', '.join(_expression(v) for v in value) + ']'
    if isinstance(value, tuple):
        return '(' + ', '.join(_expression(v) for v in value) + (',' if len(value) == 1 else '') + ')'
    if isinstance(value, dict):
        return '{' + ', '.join(_expression(k) + ': ' + _expression(v) for k, v in value.items()) + '}'
    return repr(value)


def candidate_assertions(row, limit=64):
    """Extract independent tests from original suites, never execute extraction AST."""
    tree = ast.parse(row['test_code'])
    output = []
    if row['dataset'] == 'human_eval':
        function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'check'), None)
        if function:
            for node in function.body:
                if isinstance(node, ast.Assert):
                    node = ReplaceCandidate(row['entry_point']).visit(copy.deepcopy(node))
                    node.msg = None
                    output.append(ast.unparse(ast.fix_missing_locations(node)))
    else:
        assigned = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ('inputs', 'results'):
                        assigned[target.id] = _literal(node.value)
        for inp, expected in zip(assigned.get('inputs', []), assigned.get('results', [])):
            args = inp if isinstance(inp, (tuple, list)) else [inp]
            call = row['entry_point'] + '(' + ', '.join(_expression(v) for v in args) + ')'
            if isinstance(expected, float) and math.isfinite(expected):
                output.append('assert math.isclose(' + call + ', ' + _expression(expected) + ', rel_tol=1e-7, abs_tol=1e-6)')
            else:
                output.append('assert ' + call + ' == ' + _expression(expected))
    return [s for s in dict.fromkeys(output) if valid_assertion(s, row['entry_point'])][:limit]
