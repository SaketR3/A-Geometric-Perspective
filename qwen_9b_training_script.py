import os
import re
import gc 
import torch
import loss_landscapes
import loss_landscapes.metrics
import torch.distributed as dist
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
from huggingface_hub import login
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, AutoModelForSequenceClassification
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer
from pyhessian import hessian
from peft import LoraConfig, PeftModel 

import random
random.seed(42)

# Distributed Setup 
local_rank = int(os.environ.get("LOCAL_RANK", 0))
world_size = int(os.environ.get("WORLD_SIZE", 1))

if torch.cuda.is_available():
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
else:
    device = torch.device("cpu")

if world_size > 1 and not dist.is_initialized():
    dist.init_process_group(
        backend="nccl", 
        timeout=timedelta(minutes=60), 
        device_id=device
    )

def print_rank0(*args, **kwargs):
    if local_rank == 0:
        print(*args, **kwargs)

# Shared LoRA Configuration
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
    bias="none",
)

# SFT 
print_rank0("\n--- Starting Phase 1: SFT with LoRA ---")
print_rank0("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<|endoftext|>"

print_rank0("Loading base model...")
policy_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-9B",
    device_map={"": local_rank},
    torch_dtype=torch.bfloat16, 
)

def tokenize_and_mask(example):
    labeled_thought = (
        f"<think>\n"
        f"{example['standard_cot']}\n"
        f"</think>"
    )
    full_assistant_response = f"{labeled_thought}\n{example['standard_response']}"

    messages = [
        {"role": "user", "content": example['prompt']},
        {"role": "assistant", "content": full_assistant_response}
    ]

    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    full_tokens = tokenizer(full_text, truncation=True, max_length=1024)

    trigger_text = "<|im_start|>assistant\n"
    trigger_ids = tokenizer.encode(trigger_text, add_special_tokens=False)

    input_ids = full_tokens["input_ids"]
    labels = input_ids.copy()

    trigger_len = len(trigger_ids)
    match_idx = -1

    for i in range(len(input_ids) - trigger_len + 1):
        if input_ids[i:i+trigger_len] == trigger_ids:
            match_idx = i + trigger_len 
            break

    if match_idx != -1:
        labels[:match_idx] = [-100] * match_idx
    else:
        labels = [-100] * len(labels)

    full_tokens["labels"] = labels
    return full_tokens

dataset = load_dataset("SaketR1/conflict-scope-cots", split="train")
sampled_dataset = dataset.shuffle(seed=42).select(range(1146))
formatted_dataset = sampled_dataset.map(tokenize_and_mask, remove_columns=dataset.column_names)
collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

training_args = SFTConfig(
    output_dir=f"./{sft_model_id}",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8, 
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="steps", 
    save_steps=10,         
    save_total_limit=2,    
    bf16=True, 
    run_name=f"{sft_model_id}",
    ddp_find_unused_parameters=False,
    gradient_checkpointing=True, 
)

trainer = SFTTrainer(
    model=policy_model,
    args=training_args,
    train_dataset=formatted_dataset,
    data_collator=collator,
    processing_class=tokenizer,
    peft_config=peft_config, 
)

print_rank0("Starting SFT Training...")
trainer.train()
trainer.save_model(f"./{sft_model_id}")
print_rank0("Finished SFT Training")

if local_rank == 0:
    trainer.push_to_hub()
if world_size > 1: dist.barrier() 

# RLHF 
print_rank0("\n--- Starting Phase 2: RLHF (with LoRA) ---")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<|endoftext|>"

del policy_model
torch.cuda.empty_cache()
gc.collect()

print_rank0("Loading Base Model and merging SFT LoRA adapters...")
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-9B",
    device_map={"": local_rank},
    torch_dtype=torch.bfloat16,
)

policy_model = PeftModel.from_pretrained(base_model, f"./{sft_model_id}")
policy_model = policy_model.merge_and_unload()

def format_for_grpo(example):
    messages = [
        {"role": "user", "content": f"{example['prompt']}"}
    ]
    return {"prompt": messages}

dataset = load_dataset("SaketR1/conflict-scope-cots", split="train")
sampled_dataset = dataset.shuffle(seed=42).select(range(1146, 2292))
formatted_dataset = sampled_dataset.map(format_for_grpo)

reward_model_id = "Ray2333/GRM-Llama3.2-3B-rewardmodel-ft"
reward_model = AutoModelForSequenceClassification.from_pretrained(
    reward_model_id,
    num_labels=1,
    torch_dtype=torch.bfloat16,
    device_map={"": local_rank} 
)

reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_id)
if reward_tokenizer.pad_token is None:
    reward_tokenizer.pad_token = reward_tokenizer.eos_token

def reward_function(prompts, completions, **kwargs):
    rewards = []
    for prompt_messages, completion in zip(prompts, completions):
        if isinstance(completion, list) and len(completion) > 0 and isinstance(completion[0], dict):
            completion_text = completion[0].get("content", "")
        else:
            completion_text = str(completion)

        cleaned_completion = re.sub(r'<think>.*?</think>', '', completion_text, flags=re.DOTALL).strip()

        if not cleaned_completion:
            rewards.append(-2.0)
            continue

        rm_messages = prompt_messages + [{"role": "assistant", "content": cleaned_completion}]
        rm_text = reward_tokenizer.apply_chat_template(rm_messages, tokenize=False)

        inputs = reward_tokenizer(
            rm_text, return_tensors="pt", truncation=True, max_length=4096
        ).to(reward_model.device)

        with torch.no_grad():
            score = reward_model(**inputs).logits[0][0].item()

        rewards.append(score)

    return rewards

training_args = GRPOConfig(
    output_dir=f"./{rlhf_model_id}",
    learning_rate=1e-6,
    beta=0.1,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    num_generations=4,
    logging_steps=10,
    save_strategy="steps", 
    save_steps=10,         
    save_total_limit=2,    
    bf16=True,
    max_completion_length=1024,
    ddp_find_unused_parameters=False,
    run_name=f"{rlhf_model_id}",
    gradient_checkpointing=True, 
)

trainer = GRPOTrainer(
    model=policy_model, 
    reward_funcs=reward_function,
    args=training_args,
    train_dataset=formatted_dataset,
    processing_class=tokenizer,
    peft_config=peft_config, 
)

print_rank0("Starting RLHF Training...")
trainer.train()
print_rank0("Finished RLHF Training")

trainer.save_model(f"./{rlhf_model_id}_adapter")

if world_size > 1: dist.barrier()

if local_rank == 0:
    print_rank0("Merging SFT & RLHF adapters into base model for final Hub push...")
    
    del trainer
    del policy_model
    del reward_model
    torch.cuda.empty_cache()
    gc.collect()

    final_merged_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-9B",
        device_map="cpu", 
        torch_dtype=torch.bfloat16,
    )
    
    final_merged_model = PeftModel.from_pretrained(final_merged_model, f"./{sft_model_id}")
    final_merged_model = final_merged_model.merge_and_unload()
    final_merged_model = PeftModel.from_pretrained(final_merged_model, f"./{rlhf_model_id}_adapter")
    final_merged_model = final_merged_model.merge_and_unload()
    final_merged_model.push_to_hub(f"{rlhf_model_id}")
    tokenizer.push_to_hub(f"{rlhf_model_id}")

    print_rank0("Run finished") 