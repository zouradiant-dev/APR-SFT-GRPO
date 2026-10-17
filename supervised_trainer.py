"""Assertion/format/EOS-only supervised Trainer from the SFT30 stage."""
import json
from masked_data import masked_loss

def make_trainer_class():
    import torch
    from transformers import Trainer
    class MaskedTrainer(Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            labels=inputs['labels']
            outputs=model(**{k:v for k,v in inputs.items() if k!='labels'})
            loss=masked_loss(outputs.logits,labels)
            active=int((labels[:,1:]!=-100).sum())
            finite=bool(torch.isfinite(loss))
            with self.audit_path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'event':'test_sft_loss','run_id':self.run_id,'step':self.state.global_step,
                    'active_target_tokens':active,'finite':finite,'loss':float(loss.detach())},allow_nan=False)+'\n')
            if not active or not finite:raise RuntimeError('Empty/nonfinite masked SFT loss')
            return (loss,outputs) if return_outputs else loss
    return MaskedTrainer
