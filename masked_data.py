"""Full answer teacher context; targets only assertion/format/EOS tokens.

Every target token must lie wholly inside an approved character span. Tokens
crossing a repair-code boundary are masked, rather than partially supervised.
"""
import hashlib
import json

MASK_VERSION='assertion-format-only-offset-mask-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()


def encode(row,tokenizer,max_length=1536):
    from aprkit.task import prompt,completion,FENCE,parse_answer
    answer=completion(row['supervised_tests'],row['ground_truth'])
    if not parse_answer(answer,row['entry_point'])['valid']:raise ValueError('Invalid supervised answer')
    messages=prompt(row)
    prefix=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    text=tokenizer.apply_chat_template(messages+[{'role':'assistant','content':answer}],tokenize=False)
    if not text.startswith(prefix+answer):raise ValueError('Chat template answer boundary differs')
    json_and_header=FENCE+'json\n'+json.dumps(row['supervised_tests'],ensure_ascii=False)+'\n'+FENCE+'\n'+FENCE+'python\n'
    if not answer.startswith(json_and_header):raise ValueError('Assertion/code boundary differs')
    code_start=len(prefix)+len(json_and_header)
    code_end=len(prefix)+len(answer)-(len(FENCE)+1)
    spans=[(len(prefix),code_start),(code_end,len(text))]
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=enc['input_ids'];offsets=enc['offset_mapping']
    if ids!=tokenizer.apply_chat_template(messages+[{'role':'assistant','content':answer}],tokenize=True):
        raise ValueError('Full text/chat token IDs differ')
    if len(ids)>max_length:raise ValueError('Complete training example exceeds budget; never truncate/drop')
    labels=[];active=[];boundary=[]
    for index,(left,right) in enumerate(offsets):
        selected=right>left and any(start<=left<right<=end for start,end in spans)
        if selected and left<code_end and right>code_start:raise ValueError('Repair code would enter loss')
        if not selected and any(left<edge<right for edge in (len(prefix),code_start,code_end)):
            boundary.append(index)
        labels.append(ids[index] if selected else -100)
        if selected:active.append(index)
    if not active or labels[0]!=-100:raise ValueError('Empty/invalid shifted mask')
    eos=[index for index in active if ids[index]==tokenizer.eos_token_id]
    if not eos:raise ValueError('Assistant EOS must be supervised')
    assertion_tokens=[index for index in active if offsets[index][1]<=code_start]
    if not assertion_tokens:raise ValueError('No assertion/format target')
    audit={'case_id':row['case_id'],'mask_version':MASK_VERSION,'full_tokens':len(ids),
        'supervised_tokens':len(active),'masked_tokens':len(ids)-len(active),
        'repair_code_char_span':[code_start,code_end],'approved_char_spans':[list(span) for span in spans],
        'boundary_tokens_masked':boundary,'supervised_eos_tokens':eos,
        'input_ids_sha256':digest(ids),'labels_sha256':digest(labels),
        'repair_code_target_tokens':0,'prompt_target_tokens':0,
        'supervised_text':''.join(text[left:right] for index,(left,right) in enumerate(offsets) if index in active)}
    return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':labels},audit


class MaskedCollator:
    def __init__(self,pad_token_id):self.pad_token_id=pad_token_id
    def __call__(self,features):
        import torch
        size=max(len(item['input_ids']) for item in features)
        batch={key:[] for key in ('input_ids','attention_mask','labels')}
        for item in features:
            extra=size-len(item['input_ids'])
            if len(item['labels'])!=len(item['input_ids']) or not any(v!=-100 for v in item['labels']):
                raise ValueError('Invalid mask before collation')
            batch['input_ids'].append(item['input_ids']+[self.pad_token_id]*extra)
            batch['attention_mask'].append(item['attention_mask']+[0]*extra)
            batch['labels'].append(item['labels']+[-100]*extra)
        return {key:torch.tensor(value,dtype=torch.long) for key,value in batch.items()}


def masked_loss(logits,labels):
    import torch.nn.functional as F
    target=labels[...,1:].contiguous()
    if not bool((target!=-100).any()):raise ValueError('Fully masked causal loss')
    return F.cross_entropy(logits[...,:-1,:].float().reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=-100)
