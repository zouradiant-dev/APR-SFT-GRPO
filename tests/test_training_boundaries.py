"""Exercise masks and reference-context state with fakes; no model forward."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from masked_data import encode
from aprkit.task import completion, prompt
from aprkit.development import install_fixed_sft_reference


class CharacterTokenizer:
    eos_token_id=1

    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=False):
        text='USER: '+messages[0]['content']+'\nASSISTANT: '
        if len(messages)>1:
            text+=messages[1]['content']+'<EOS>'
        return self(text)['input_ids'] if tokenize else text

    def __call__(self,text,**unused):
        eos=text.endswith('<EOS>')
        body=text[:-5] if eos else text
        ids=[ord(c)+10 for c in body]
        offsets=[(i,i+1) for i in range(len(body))]
        if eos:
            ids.append(1);offsets.append((len(body),len(text)))
        return {'input_ids':ids,'offset_mapping':offsets}


class SupervisionMaskTests(unittest.TestCase):
    def test_only_assertion_format_and_eos_are_direct_targets(self):
        row={'case_id':'synthetic','question':'Return x.','entry_point':'f',
             'buggy_code':'def f(x):\n    return 0\n','ground_truth':'def f(x):\n    return x\n',
             'supervised_tests':['assert f(1) == 1','assert f(2) == 2','assert f(3) == 3']}
        tokenizer=CharacterTokenizer()
        features,audit=encode(row,tokenizer,max_length=5000)
        lo,hi=audit['repair_code_char_span']
        full=tokenizer.apply_chat_template(prompt(row)+[{'role':'assistant',
                 'content':completion(row['supervised_tests'],row['ground_truth'])}])
        offsets=tokenizer(full)['offset_mapping']
        for label,(left,right) in zip(features['labels'],offsets):
            if label!=-100:
                self.assertFalse(left<hi and right>lo)
                self.assertTrue(any(a<=left<right<=b for a,b in audit['approved_char_spans']))
        self.assertEqual(features['labels'][-1],tokenizer.eos_token_id)
        self.assertEqual(audit['prompt_target_tokens'],0)
        self.assertEqual(audit['repair_code_target_tokens'],0)
        with self.assertRaises(ValueError):encode(row,tokenizer,max_length=10)


class FakeParameter:
    def __init__(self,value,trainable):self.value=value;self.requires_grad=trainable
    def requires_grad_(self,value):self.requires_grad=value
    def detach(self):return self
    def cpu(self):return self
    def clone(self):return copy.copy(self)


class FakeModel:
    def __init__(self):
        self.peft_config={'default':SimpleNamespace(r=16)}
        self.active_adapter='default'
        self.actor=FakeParameter(1,True);self.reference=FakeParameter(2,False)
    def load_adapter(self,*unused,**kwargs):self.peft_config[kwargs['adapter_name']]=SimpleNamespace(r=16)
    def named_parameters(self):return [('layer.lora_A.default.weight',self.actor),('layer.lora_A.frozen_sft.weight',self.reference)]
    def parameters(self):return [self.actor,self.reference]
    def modules(self):return []
    def set_adapter(self,name):
        self.active_adapter=name
        self.actor.requires_grad=(name=='default');self.reference.requires_grad=(name=='frozen_sft')
    def save_pretrained(self,*args,**kwargs):return kwargs


class ReferenceContextTests(unittest.TestCase):
    def test_reference_never_coactivates_and_gradient_flags_restore_after_exception(self):
        model=FakeModel()
        fake_peft=SimpleNamespace(get_peft_model_state_dict=lambda m,adapter_name: {'weight':m.reference})
        fake_torch=SimpleNamespace(equal=lambda a,b:a.value==b.value)
        with patch('importlib.metadata.version',side_effect=lambda name:{'trl':'0.18.2','peft':'0.15.2'}[name]), \
             patch.dict(sys.modules,{'peft':fake_peft,'torch':fake_torch}):
            verify=install_fixed_sft_reference(model,'external-adapter')
            with self.assertRaisesRegex(RuntimeError,'synthetic failure'):
                with model.disable_adapter():
                    self.assertEqual(model.active_adapter,'frozen_sft')
                    self.assertFalse(any(p.requires_grad for p in model.parameters()))
                    raise RuntimeError('synthetic failure')
            self.assertEqual(model.active_adapter,'default')
            self.assertTrue(model.actor.requires_grad);self.assertFalse(model.reference.requires_grad)
            self.assertEqual(verify()['reference_context_calls'],1)
            self.assertEqual(model.save_pretrained('out')['selected_adapters'],['default'])
            model.reference.value=3
            with self.assertRaisesRegex(RuntimeError,'reference changed'):verify()


if __name__=='__main__':unittest.main()
