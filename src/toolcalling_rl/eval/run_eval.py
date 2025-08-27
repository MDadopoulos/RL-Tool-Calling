import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from ..utils.io import jsonl_read
from ..reward.toolcalling_rew import binary_reward

def _load_processed(jsonl_path: str):
    return list(jsonl_read(jsonl_path))

def _infer_batch(model, tokenizer, prompts, gen_kwargs):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.batch_decode(out, skip_special_tokens=True)

def eval_local(dataset_path: str, ckpt_dir: str, batch_size: int=4):
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)

    rows = _load_processed(dataset_path)
    gen_kwargs = dict(max_new_tokens=256, do_sample=False, temperature=0.0)
    outputs = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i+batch_size]
        prompts = [r["prompt"] for r in chunk]
        texts = _infer_batch(model, tokenizer, prompts, gen_kwargs)
        for t, r in zip(texts, chunk):
            outputs.append((t, r["gt_calls"]))

    total = len(outputs)
    ok = sum(int(binary_reward(t, gt) == 1.0) for t, gt in outputs)
    print(json.dumps({"functional_correct_rate": ok / max(total,1)}, indent=2))
