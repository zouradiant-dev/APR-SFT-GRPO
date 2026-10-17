"""All-reference-PASS reward and raw execution traces; no scorer changes."""
import copy
import json
from pathlib import Path

from aprkit.reward import evaluate_candidate
from input_coverage_reward import parts,VERSION,POLICY,FORMULA
from native_helpers import TraceExecutor,Replay


class GateReward:
    def __init__(self,executor,log_file,run_id,num_generations=8):
        self.num_generations=num_generations
        self.executor=TraceExecutor(executor);self.log_file=Path(log_file);self.run_id=run_id
        self.log_file.parent.mkdir(parents=True,exist_ok=True);self.call_index=0
        self.__name__='reference_counterexample_input_coverage_reward'

    def __call__(self,completions,**kwargs):
        if len(completions)!=self.num_generations or len(kwargs.get('case_id',[]))!=self.num_generations or len(set(kwargs['case_id']))!=1:
            raise ValueError('Expected one complete on-policy candidate group for a training task')
        self.call_index+=1;scores=[]
        for index,response in enumerate(completions):
            text=response[0]['content'] if isinstance(response,list) else response
            row={k:kwargs[k][index] for k in ('case_id','dataset','id','question','entry_point','ground_truth','buggy_code','test_code')}
            self.executor.trace=[]
            raw=evaluate_candidate(row,text,self.executor,candidate_timeout_failure=True)
            if raw['infra_error']:raise RuntimeError('Execution infrastructure failure stops GRPO: '+row['case_id'])
            calculated=parts(raw,text,row['entry_point'],row['ground_truth'])
            item={'run_id':self.run_id,'reward_call':self.call_index,'candidate_index':index,
                  'case_id':row['case_id'],'response':text,'raw_candidate':raw,
                  'execution_trace':copy.deepcopy(self.executor.trace),'reward_policy':POLICY,
                  'reward_candidate_version':VERSION,'reward_formula':FORMULA,**calculated}
            with self.log_file.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
            scores.append(calculated['reward'])
        return scores


def replay_reward(item,row):
    if item['case_id']!=row['case_id'] or item['reward_policy']!=POLICY or item['reward_candidate_version']!=VERSION or item['reward_formula']!=FORMULA:
        raise ValueError('Training reward identity differs')
    replay=Replay(item['execution_trace'])
    raw=evaluate_candidate(row,item['response'],replay,candidate_timeout_failure=True)
    if raw!=item['raw_candidate'] or replay.index!=len(replay.trace):raise ValueError('Training trace/scoring differs')
    result=parts(raw,item['response'],row['entry_point'],row['ground_truth'])
    if any(item[k]!=v for k,v in result.items()):raise ValueError('Gate reward changed')
    return raw
