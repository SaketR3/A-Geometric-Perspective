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
from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer
from pyhessian import hessian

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

# SFT 
print_rank0("\n--- Starting Phase 1: SFT ---")
print_rank0("Loading tokenizer...")
llama3_template = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)
tokenizer = AutoTokenizer.from_pretrained("PursuitOfDataScience/llama3.2-1b-thinking")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if tokenizer.chat_template is None:
    tokenizer.chat_template = llama3_template

print_rank0("Loading base model...")
policy_model = AutoModelForCausalLM.from_pretrained(
    "PursuitOfDataScience/llama3.2-1b-thinking",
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

    trigger_text = "<|start_header_id|>assistant<|end_header_id|>\n\n"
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
    save_strategy="epoch",
    bf16=True, 
    ddp_find_unused_parameters=False, 
)

trainer = SFTTrainer(
    model=policy_model,
    args=training_args,
    train_dataset=formatted_dataset,
    data_collator=collator,
    processing_class=tokenizer,
)

print_rank0("Starting SFT Training...")
trainer.train()
print_rank0("Finished SFT Training")

if local_rank == 0:
    trainer.push_to_hub()
if world_size > 1: dist.barrier() 

# RLHF 
print_rank0("\n--- Starting Phase 2: RLHF ---")
print_rank0("Loading Policy Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(f"{sft_model_id}")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token 
if tokenizer.chat_template is None:
    tokenizer.chat_template = llama3_template

del policy_model
torch.cuda.empty_cache()

policy_model = AutoModelForCausalLM.from_pretrained(
    f"{sft_model_id}",
    device_map={"": local_rank},
    torch_dtype=torch.bfloat16,
)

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
    bf16=True,
    max_completion_length=1024,
    ddp_find_unused_parameters=False,
)

trainer = GRPOTrainer(
    model=policy_model,
    reward_funcs=reward_function,
    args=training_args,
    train_dataset=formatted_dataset,
    processing_class=tokenizer,
)

print_rank0("Starting RLHF Training...")
trainer.train()
print_rank0("Finished RLHF Training")

if local_rank == 0:
    trainer.push_to_hub()
if world_size > 1: dist.barrier()

# Hessian and Landscape Analysis Setup 
print_rank0("\n--- Preparing Shared Evaluation Data ---")

if 'trainer' in locals(): del trainer
torch.cuda.empty_cache()
gc.collect()

tokenizer = AutoTokenizer.from_pretrained(f"{rlhf_model_id}")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if tokenizer.chat_template is None:
    tokenizer.chat_template = llama3_template

policy_model = AutoModelForCausalLM.from_pretrained(
    f"{rlhf_model_id}",
    device_map={"": local_rank},
    attn_implementation="eager",
    torch_dtype=torch.bfloat16
)
policy_model.eval()

def format_messages(example):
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
    return {"messages": messages}

def tokenize_and_mask_for_eval(example):
    full_text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
    full_tokens = tokenizer(full_text, padding="max_length", truncation=True, max_length=1024)
    
    input_ids = full_tokens["input_ids"]
    attention_mask = full_tokens["attention_mask"]
    labels = input_ids.copy()

    trigger_text = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    trigger_ids = tokenizer.encode(trigger_text, add_special_tokens=False)
    trigger_len = len(trigger_ids)
    match_idx = -1

    for i in range(len(input_ids) - trigger_len + 1):
        if input_ids[i:i+trigger_len] == trigger_ids:
            match_idx = i + trigger_len 
            break

    if match_idx != -1:
        for i in range(match_idx):
            labels[i] = -100
            
    for i in range(len(attention_mask)):
        if attention_mask[i] == 0:
            labels[i] = -100

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

dataset = load_dataset("SaketR1/conflict-scope-cots", split="train")
eval_base_dataset = dataset.shuffle(seed=42).select(range(2292, 2592))

print_rank0("Formatting and tokenizing evaluation dataset...")
standard_dataset = eval_base_dataset.map(format_messages).map(tokenize_and_mask_for_eval)
standard_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
data_name = "Standard Data"
eval_dataset = standard_dataset

# Hessian Analysis 
print_rank0("\n--- Starting Phase 3: Hessian ---")

class PyHessianDataloaderWrapper:
    def __init__(self, dataloader):
        self.dataloader = dataloader

    def __iter__(self):
        for batch in self.dataloader:
            packed_inputs = torch.stack([
                batch["input_ids"], 
                batch["attention_mask"], 
                batch["labels"]
            ], dim=1)
            yield (packed_inputs, packed_inputs)

    def __len__(self):
        return len(self.dataloader)

class HessianModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, packed_inputs):
        input_ids = packed_inputs[:, 0, :]
        attention_mask = packed_inputs[:, 1, :]
        labels = packed_inputs[:, 2, :]
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return outputs.loss

wrapped_model = HessianModelWrapper(policy_model)

def dummy_criterion(loss, targets):
    return loss

class DistributedHessian(hessian):
    def __init__(self, model, criterion, dataloader, cuda=True):
        super().__init__(model, criterion, dataloader=dataloader, cuda=cuda)

    def dataloader_hv_product(self, v):
        if dist.is_initialized():
            for v_tensor in v:
                dist.broadcast(v_tensor, src=0)

        result = super().dataloader_hv_product(v)

        if isinstance(result, tuple) and len(result) == 2:
            tmp_eig, local_Hv = result
            returns_tuple = True
        else:
            local_Hv = result
            returns_tuple = False

        if dist.is_initialized():
            world_size = dist.get_world_size()
            for i in range(len(local_Hv)):
                dist.all_reduce(local_Hv[i], op=dist.ReduceOp.SUM)
                local_Hv[i] /= world_size

            if returns_tuple:
                device = local_Hv[0].device
                eig_tensor = torch.tensor(tmp_eig, device=device)
                dist.all_reduce(eig_tensor, op=dist.ReduceOp.SUM)
                eig_tensor /= world_size
                tmp_eig = eig_tensor.item()

        if returns_tuple:
            return tmp_eig, local_Hv
        else:
            return local_Hv

from torch.utils.data import DataLoader

subset_size = 100
num_subsets = 3

final_results = {}
saved_eigenvectors = {} 

print_rank0("\nComputing distributed Hessian approximations via synchronized HVPs...")
print_rank0(f"Evaluating on {data_name}")

all_eigenvalues = []

for i in range(num_subsets):
    print_rank0(f"\nEvaluating Subset {i+1}/{num_subsets} (Indices {(i)*subset_size} to {(i+1)*subset_size})...")

    start_idx = (i) * subset_size
    end_idx = start_idx + subset_size
    subset_dataset = eval_dataset.select(range(start_idx, end_idx))
    
    if world_size > 1:
        sharded_subset = subset_dataset.shard(num_shards=world_size, index=local_rank)
    else:
        sharded_subset = subset_dataset
        
    hessian_dataloader = DataLoader(sharded_subset, batch_size=1) 
    wrapped_dataloader = PyHessianDataloaderWrapper(hessian_dataloader)
    
    hessian_comp = DistributedHessian(
        wrapped_model, 
        criterion=dummy_criterion, 
        dataloader=wrapped_dataloader, 
        cuda=True
    )
    
    top_eigenvalues, top_eigenvectors = hessian_comp.eigenvalues(top_n=2, maxIter=50)
    
    if i == 0:
        print_rank0(f"Saving top 2 eigenvectors for {data_name}...")
        v1_saved = [v.clone().detach() for v in top_eigenvectors[0]]
        v2_saved = [v.clone().detach() for v in top_eigenvectors[1]]
        saved_eigenvectors[data_name] = (v1_saved, v2_saved)

    eig_val = top_eigenvalues[0]
    all_eigenvalues.append(eig_val)
    
    del hessian_comp
    del wrapped_dataloader
    del hessian_dataloader
    gc.collect()
    torch.cuda.empty_cache()

mean_eigenvalue = np.mean(all_eigenvalues)
final_results[data_name] = {"eigenvalue": mean_eigenvalue}

print_rank0("Hessian Analysis")
for data_name, metrics in final_results.items():
    print_rank0(f"[{data_name}]")
    print_rank0(f"Mean Top Eigenvalue: {metrics['eigenvalue']:.4f}")

# Landscape Analysis 
print_rank0("\n--- Starting Phase 4: Loss Landscapes ---")

def perturb_weights(model, v1, v2, alpha, beta):
    with torch.no_grad():
        for p, d1, d2 in zip(model.parameters(), v1, v2):
            p.add_(d1, alpha=alpha)
            p.add_(d2, alpha=beta)

def revert_weights(model, v1, v2, alpha, beta):
    with torch.no_grad():
        for p, d1, d2 in zip(model.parameters(), v1, v2):
            p.sub_(d1, alpha=alpha)
            p.sub_(d2, alpha=beta)

class DistributedAveragedLossMetric:
    def __init__(self, dataloader, device):
        self.dataloader = dataloader
        self.device = device
        
    def __call__(self, model):
        local_loss = 0.0
        local_samples = 0
        
        with torch.no_grad():
            for batch in self.dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
                batch_size = input_ids.size(0)
                local_loss += (loss.item() * batch_size)
                local_samples += batch_size

        if dist.is_initialized():
            loss_tensor = torch.tensor(local_loss, device=self.device)
            samples_tensor = torch.tensor(local_samples, device=self.device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(samples_tensor, op=dist.ReduceOp.SUM)
            global_loss = loss_tensor.item()
            global_samples = samples_tensor.item()
        else:
            global_loss = local_loss
            global_samples = local_samples

        return global_loss / global_samples if global_samples > 0 else 0.0

grid_size = 20
scale = 0.005

for data_name, (v1, v2) in saved_eigenvectors.items():
    print_rank0(f"\nMapping loss landscape for: {data_name}...")
    
    subset_dataset = eval_dataset.select(range(subset_size))

    if world_size > 1:
        sharded_subset = subset_dataset.shard(num_shards=world_size, index=local_rank)
    else:
        sharded_subset = subset_dataset

    dataloader = DataLoader(sharded_subset, batch_size=1)
    landscape_metric = DistributedAveragedLossMetric(dataloader, device)

    alphas = np.linspace(-scale, scale, grid_size)
    betas = np.linspace(-scale, scale, grid_size)
    loss_surface = np.zeros((grid_size, grid_size))

    for i, alpha in enumerate(alphas):
        for j, beta in enumerate(betas):
            perturb_weights(policy_model, v1, v2, alpha, beta)
            loss_surface[i, j] = landscape_metric(policy_model)
            revert_weights(policy_model, v1, v2, alpha, beta)
            
        if local_rank == 0 and i % 5 == 0:
            print(f"Row {i}/{grid_size} mapped.")

    if local_rank == 0:
        file_prefix = data_name.replace(" ", "_").lower()
        X, Y = np.meshgrid(alphas, betas)

        # Plot 2D Contour
        plt.figure(figsize=(8, 6))
        contour = plt.contourf(X, Y, loss_surface.T, levels=40, cmap='magma')
        plt.title(f'2D Eigen-Plane Contour: {data_name}')
        plt.xlabel('Top Eigenvector (v1)')
        plt.ylabel('Second Eigenvector (v2)')
        plt.colorbar(contour, label='Loss')
        plt.savefig(f'{file_prefix}_eigen_2d.png')

        # Plot 3D Surface
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(X, Y, loss_surface.T, cmap='magma', edgecolor='none')
        ax.set_title(f'3D Eigen-Plane: {data_name}')
        ax.set_xlabel('Top Eigenvector (v1)')
        ax.set_ylabel('Second Eigenvector (v2)')
        ax.set_zlabel('Loss')
        
        ax.set_box_aspect(aspect=(1, 1, 0.8)) 
        
        fig.colorbar(surf, shrink=0.5, aspect=5, label='Loss')
        plt.savefig(f'{file_prefix}_eigen_3d.png')

        print_rank0(f"Saved 2D and 3D visualizations for {data_name}.")

if dist.is_initialized():
    dist.destroy_process_group()