"""Load one trainable rank16 actor on the original frozen base."""
from aprkit.development import ACTOR, check_actor

def load_actor(config, resume=None, cpu=False):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(config['model_path'], local_files_only=True,
        trust_remote_code=False, torch_dtype=torch.float32 if cpu else torch.bfloat16, attn_implementation='sdpa')
    tokenizer = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    source = resume or config.get('initial_adapter')
    if source:
        model = PeftModel.from_pretrained(model, source, is_trainable=True)
        actual = model.peft_config[ACTOR]
        expected = config['lora']
        if actual.r != expected['r'] or actual.lora_alpha != expected['lora_alpha'] or set(actual.target_modules) != set(expected['target_modules']):
            raise ValueError('Warm-start LoRA structure differs')
        actual.lora_dropout = expected['lora_dropout']
        for module in model.modules():
            if hasattr(module, 'lora_dropout') and ACTOR in module.lora_dropout:
                module.lora_dropout[ACTOR].p = expected['lora_dropout']
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', bias='none', **config['lora']))
    check_actor(model)
    model.config.use_cache = False
    return model, tokenizer
