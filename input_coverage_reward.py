"""Small, gated bonus for distinct literal input signatures; never execute tests."""
import ast
import json
import math

from aprkit.task import parse_answer
from counterexample_reward import parts as previous_parts

VERSION = 'reference-pass-counterexample-input-diversity-v1'
POLICY = 'reference_counterexample_input_coverage_v1'
BONUS_WEIGHT = 0.1
FORMULA = 'Q * V * [0.75J + 0.25(0.1F + 0.6B + 0.2V + 0.1C) + 0.1D]'
INPUT_VERSION = 'bound-typed-literal-single-entry-input-v1'


def typed(value):
    # Preserve argument types, list/tuple identity and dict insertion order.
    if value is None:return ['none']
    if isinstance(value,bool):return ['bool',value]
    if isinstance(value,int):return ['int',str(value)]
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('Nonfinite input signature')
        return ['float',repr(0. if value==0 else value)]
    if isinstance(value,str):return ['str',value]
    if isinstance(value,bytes):return ['bytes',value.hex()]
    if isinstance(value,(list,tuple)):
        return ['list' if isinstance(value,list) else 'tuple',[typed(v) for v in value]]
    if isinstance(value,dict):return ['dict',[[typed(k),typed(v)] for k,v in value.items()]]
    if isinstance(value,(set,frozenset)):
        items=[typed(v) for v in value]
        return ['set',sorted(items,key=lambda v:json.dumps(v,ensure_ascii=False))]
    raise ValueError('Unsupported literal input')


def input_signature(assertion,entry_point,reference_code):
    """At most one signature per assertion; RHS and repeated calls cannot pad D."""
    calls=[n for n in ast.walk(ast.parse(assertion)) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Name) and n.func.id==entry_point]
    if len(calls)!=1:return None
    call=calls[0]
    if any(isinstance(n,ast.Starred) for n in call.args) or any(k.arg is None for k in call.keywords):return None
    try:
        definitions=[n for n in ast.parse(reference_code).body if isinstance(n,ast.FunctionDef) and n.name==entry_point]
        if len(definitions)!=1:return None
        formals=definitions[0].args
        if formals.vararg or formals.kwarg:return None
        positional=formals.posonlyargs+formals.args;names=[v.arg for v in positional]
        keyword_only=[v.arg for v in formals.kwonlyargs];ordered=names+keyword_only
        if len(call.args)>len(names):return None
        bound={name:typed(ast.literal_eval(value)) for name,value in zip(names,call.args)}
        for keyword in call.keywords:
            if keyword.arg in bound or keyword.arg not in ordered or keyword.arg in [v.arg for v in formals.posonlyargs]:return None
            bound[keyword.arg]=typed(ast.literal_eval(keyword.value))
        defaults=dict(zip(names[len(names)-len(formals.defaults):],formals.defaults)) if formals.defaults else {}
        defaults.update({name:value for name,value in zip(keyword_only,formals.kw_defaults) if value is not None})
        for name in ordered:
            if name not in bound:
                if name not in defaults:return None
                bound[name]=typed(ast.literal_eval(defaults[name]))
    except (ValueError,TypeError,SyntaxError,RecursionError):
        # Nonliteral tests retain their original task reward, but no guessed bonus.
        return None
    return json.dumps([[name,bound[name]] for name in ordered],ensure_ascii=False,separators=(',',':'))


def diversity(tests,entry_point,reference_code):
    signatures=[input_signature(t,entry_point,reference_code) for t in tests]
    distinct=len({s for s in signatures if s is not None})
    return {'input_signature_version':INPUT_VERSION,'assertion_count':len(tests),
            'literal_signature_assertions':sum(s is not None for s in signatures),
            'distinct_literal_inputs':distinct,'input_signatures':signatures,
            'input_diversity':max(0,min(3,distinct)-1)/2}


def parts(value,response,entry_point,reference_code):
    previous=previous_parts(value)
    parsed=parse_answer(response,entry_point)
    if parsed['valid']!=bool(value['format']):raise ValueError('Format metadata/response differ')
    tests=parsed['tests'] if parsed['valid'] else []
    if parsed['valid']:
        if len(tests)!=len(value['reference_statuses']):raise ValueError('Assertion count/trace differ')
        valid=[t for t,a,b in zip(tests,value['reference_statuses'],value['bug_statuses'])
               if a['status']=='PASS' and b['status'] in ('ASSERT_FAIL','PROGRAM_EXCEPTION')]
        if valid!=value['valid_tests']:raise ValueError('Valid counterexample identity differs')
    feature=diversity(tests,entry_point,reference_code)
    eligible=previous['quality_gate'] and previous['counterexample_gate']
    bonus=BONUS_WEIGHT*feature['input_diversity'] if eligible else 0.
    return {**previous,**feature,'base_gate_reward':previous['reward'],
            'input_coverage_bonus':bonus,'reward':previous['reward']+bonus}


def score(value,response,entry_point,reference_code):return parts(value,response,entry_point,reference_code)['reward']
