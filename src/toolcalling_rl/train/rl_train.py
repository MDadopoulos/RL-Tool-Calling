import os, yaml, json, numpy as np
from collections import deque, defaultdict
import wandb

from datasets import Dataset,load_from_disk
from transformers import AutoTokenizer
from unsloth import FastLanguageModel
from trl import GRPOTrainer, GRPOConfig

from transformers import set_seed,enable_full_determinism
from ..reward.toolcalling_rew import toolcall_reward

def train_from_yaml(cfg_path: str, data_dir: str = "data/processed/toolcall_data"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # --- env overrides for convenience ---
    cfg["model_name"] = os.environ.get("MODEL_NAME", cfg["model_name"])
    cfg["output_dir"] = os.environ.get("OUTPUT_DIR", cfg["output_dir"])
    wandb_project = os.environ.get("WANDB_PROJECT", cfg["toolcalling-rl"])
    # --- W&B init ---
    wandb.init(
        project=wandb_project,
        name=os.environ.get("WANDB_RUN_NAME","qwen3-8b-grpo"),
        config=cfg,
        tags=os.environ.get("WANDB_TAGS","").split(",") if os.environ.get("WANDB_TAGS") else None,  # ⬅️
    
    )
    # env/YAML/sweep overrides (seed)
    seed = None
    if "seed" in cfg:
        seed = int(cfg["seed"])
    elif os.environ.get("SEED"):
        seed = int(os.environ["SEED"])
    else:
        seed = 42


    set_seed(seed)
    # enable_full_determinism(seed)  # ⬅

    model_name  = cfg["model_name"]
    out_dir     = cfg["output_dir"]
    max_seq_len = cfg.get("max_seq_len", 4096)
    lora = cfg.get("lora", {})
    gen  = cfg.get("generate", {})
    grpo = cfg.get("grpo", {})
    logging_cfg = cfg.get("logging", {})

    #from transformers.trainer_utils import get_last_checkpoint

    # # Check for last checkpoint
    # last_checkpoint = None
    # if os.path.isdir(out_dir):
    #     last_checkpoint = get_last_checkpoint(out_dir)
    # if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
    #     logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")
    # Load model/tokenizer via Unsloth (QLoRA)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_len,
        load_in_4bit = False, # False for LoRA 16bit
        fast_inference = True, # Enable vLLM fast inference
        max_lora_rank = lora.get("r", 32),
        gpu_memory_utilization = 0.7, # Reduce if out of memory
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora.get("r", 32),
        lora_alpha=lora.get("alpha", 64),
        lora_dropout=lora.get("dropout", 0.0),
        target_modules=lora.get("target_modules"),
        use_gradient_checkpointing = "unsloth", # # Enable long context finetuning Reduces memory usage
        random_state = seed,  # Ensure reproducibility
    )
    wandb.watch(model, log="all", log_freq=10)##or 100? is in batches

    train_ds = load_from_disk(data_dir)
    
   

    # Rolling stats
    reward_window = deque(maxlen=512)
    step = {"i": 0}

    def reward_func(prompts, completions, expected_calls, **kwargs) -> list[float]:
        """Reward function that checks if the completion is the same as the ground truth."""
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        agg = defaultdict(int)
        resp_token_lens = []
        resp_char_lens = []
        
        for out, gt in zip(contents, expected_calls):
            r, d = toolcall_reward(out, gt)
            rewards.append(r)
            for k, v in d.items():
                agg[k] += int(v)
            # lengths
            resp_char_lens.append(len(out))
            try:
                resp_token_lens.append(len(tokenizer(out, add_special_tokens=False).input_ids))
            except Exception:
                resp_token_lens.append(0)

        reward_window.extend(rewards)
        step["i"] += 1

        if step["i"] % 50 == 0:
            n = max(len(contents), 1)
            log = {
                "train/reward_mean_512": float(np.mean(reward_window)) if reward_window else 0.0,
                "train/reward_mean_batch": float(np.mean(rewards)),
                "train/format_has_think": agg["has_think"] / n,
                "train/format_has_call_block": agg["has_call_block"] / n,
                "train/valid_format": agg["valid_format"] / n,
                "train/name_match": agg["name_match"] / n,
                "train/args_match": agg["args_match"] / n,
                "train/fully_correct": agg["fully_correct"] / n,
                "train/resp_char_len_mean": float(np.mean(resp_char_lens)),
                "train/resp_token_len_mean": float(np.mean(resp_token_lens)),
            }
            wandb.log(log)
        
        return rewards
    
    
 
    
    cfg_trainer = GRPOConfig(
        
        
        #Parameters that control the training
        epsilon=grpo.get("epsilon", 0.2),              # clip range
        epsilon_high=grpo.get("epsilon_high", 0.28),    #clip range for positive advantages Paper DAPO recommends 0.28.
        beta=grpo.get("beta", 0.001),    # KL coefficient, KL off (common in GRPO/DAPO setups)
        loss_type=grpo.get("loss_type", "dapo"),        
        
        #importance_sampling_level =grpo.get("importance_sampling_level","token"), # 0: none, 1: min, 2: full
        #scale_rewards=grpo.get("scale_rewards", False),          # avoid difficulty-bias default is True or groups...false recommended from dr grpo
        learning_rate=grpo.get("learning_rate", 5e-6),
        weight_decay=grpo.get("weight_decay", 0.01),
        warmup_ratio=grpo.get("warmup_ratio", 0.1),
        lr_scheduler_type=grpo.get("lr_scheduler_type", "cosine"),

        # Parameters that control the data preprocessing
        max_prompt_length = cfg.get("max_prompt_length", 4096),
        num_generations=grpo.get("num_generations", 4), # number of samples to generate from each prompt
        max_completion_length=gen.get("max_completion_length", 8192),

        #Parameters that control generation
        temperature=gen.get("temperature", 0.6),
        top_p=gen.get("top_p", 0.95),
        top_k=gen.get("top_k", 20),
        min_p=gen.get("minP", 0),

        # Other parameters
        bf16=True,
        gradient_checkpointing=True,
        per_device_train_batch_size=grpo.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=grpo.get("gradient_accumulation_steps", 8),#The number of micro-batches to process before performing a single model weight update.
        num_train_epochs=grpo.get("num_train_epochs", 3),
        #max_steps=grpo.get("max_steps", 3000),

        output_dir=out_dir,
        seed=seed, 
        logging_steps=logging_cfg.get("logging_steps", 50),
        save_steps=logging_cfg.get("save_steps", 500),
        model_init_kwargs={"torch_dtype":"bfloat16"},
        report_to=["wandb"],  # enable HF → W&B bridge
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=cfg_trainer,
        train_dataset=train_ds,
        reward_funcs= reward_func,
    )

    trainer.train()
    wandb.finish()

    ##for no Lora
    # trainer.save_model(out_dir) # can reload it using from_pretrained()
    # tokenizer.save_pretrained(out_dir)

    # to load later
    # trainer.train(resume_from_checkpoint=True)  # auto-picks the latest in output_dir
    # # Or
    # trainer = GRPOTrainer(..., args=args, ...)
    # trainer.train(resume_from_checkpoint="runs/grpo-qwen/checkpoint-1500")



    model.save_pretrained(os.path.join(out_dir,"lora_adapter"))  # Saves adapter weights only
    tokenizer.save_pretrained(os.path.join(out_dir,"tokenizer"))


    # Or, if you want to merge the LoRA weights into the base model (be careful, this is irreversible):
    #Merge LoRA into the base model and save a single, full model:
    # merged = trainer.model.merge_and_unload()   # applies LoRA deltas to base #(Use merge_and_unload() to produce a normal AutoModelForCausalLM with LoRA baked in.) 
    # merged.save_pretrained("runs/grpo-qwen-merged", safe_serialization=True)
    # tokenizer.save_pretrained("runs/grpo-qwen-merged")

    #unsolth
    #model.save_pretrained_merged("model", tokenizer, save_method="merged_16bit")


    #pushing to hub
    model_id = os.path.basename(out_dir)
    repo_id = f"mikedad/{model_id}"

    # from huggingface_hub import create_repo, HfApi
    # create_repo(repo_id, repo_type="model", exist_ok=True)

    # HfApi().upload_folder(repo_id=repo_id, folder_path=os.path.join(out_dir,"lora_adapter"), repo_type="model")

    model.push_to_hub(repo_id)


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="Train RL model from YAML config.")
    parser.add_argument("--cfg_path", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--data_dir", type=str, default="data/processed/toolcall_data", help="Path to processed data directory")
    args = parser.parse_args()
    train_from_yaml(args.cfg_path, args.data_dir)
    