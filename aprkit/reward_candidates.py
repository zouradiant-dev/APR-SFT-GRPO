"""Checked reward components and the TRL0.18.2 group normalization diagnostic."""
import math

def components(result):
    if result.get('infra_error') is not False or result.get('reward') is None:
        raise ValueError('Infrastructure failure must not become a semantic reward')
    values={}
    for key in ('format','base','test','consistency'):
        value=result[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('Invalid reward component: '+key)
        values[key]=float(value)
    if values['format'] not in (0,1) or values['base'] not in (0,1):
        raise ValueError('Format and original-suite repair must be binary')
    joint=result['joint_success']
    if not isinstance(joint,bool):
        raise ValueError('Joint success must be boolean')
    tests=result.get('valid_tests')
    if values['format']==0:
        if any(values[k]!=0 for k in ('base','test','consistency')) or joint:
            raise ValueError('Invalid-format candidate has inconsistent labels')
        tests=[]
    elif not isinstance(tests,list):
        raise ValueError('Valid-test metadata required for parsed candidates')
    if bool(tests)!=(values['test']>0) or (not tests and values['consistency']!=0):
        raise ValueError('Test labels and execution metadata disagree')
    if joint!=(values['base']==1 and bool(tests) and values['consistency']==1):
        raise ValueError('Joint-success label differs from components')
    baseline=.1*values['format']+.6*values['base']+.2*values['test']+.1*values['consistency']
    logged=result.get('baseline_reward',result['reward'])
    if not isinstance(logged,(int,float)) or not math.isclose(logged,baseline,abs_tol=1e-9):
        raise ValueError('Logged baseline reward differs from components')
    return baseline,joint,tests


def group_advantages(scores,epsilon=1e-4):
    """TRL0.18.2 group normalization: sample std, then add epsilon."""
    if len(scores)<2 or any(not math.isfinite(s) for s in scores) or epsilon<0:
        raise ValueError('Invalid reward group')
    mean=sum(scores)/len(scores)
    std=math.sqrt(sum((s-mean)**2 for s in scores)/(len(scores)-1))
    if std==0:return [0.0]*len(scores)
    return [(s-mean)/(std+epsilon) for s in scores]
