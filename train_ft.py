
# train_ft.py — minimal LoRA fine-tune without TRL
import os
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          DataCollatorForLanguageModeling, TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model

BASE = os.getenv("BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
OUT  = os.getenv("OUT_DIR", "./ft_adapters")
MAXLEN = int(os.getenv("MAXLEN", "512"))

tok = AutoTokenizer.from_pretrained(BASE, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def to_text(ex):
    ins = ex["instruction"].strip()
    inp = (ex.get("input") or "").strip()
    out = ex["output"].strip()
    if inp:
        return f"### Instruction:\n{ins}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
    return f"### Instruction:\n{ins}\n\n### Response:\n{out}"

ds = load_dataset("json", data_files="data/faq_ft.jsonl")["train"]
ds = ds.map(lambda ex: {"text": to_text(ex)})

def tokenize_fn(ex):
    enc = tok(ex["text"], truncation=True, max_length=MAXLEN)
    enc["labels"] = enc["input_ids"].copy()
    return enc

tok_ds = ds.map(tokenize_fn, remove_columns=ds.column_names)

model = AutoModelForCausalLM.from_pretrained(BASE)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
model = get_peft_model(model, lora)

collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

args = TrainingArguments(
    output_dir=OUT,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="epoch",
    fp16=False, bf16=False
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tok_ds,
    data_collator=collator,
)

trainer.train()
model.save_pretrained(OUT)  # saves LoRA adapters
tok.save_pretrained(OUT)
print(f"Saved LoRA adapters to {OUT}")


# # train_ft.py

# import os, json
# from datasets import load_dataset
# from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
# from peft import LoraConfig, get_peft_model
# from trl import SFTTrainer

# BASE = os.getenv("BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
# OUT  = os.getenv("OUT_DIR", "./ft_adapters")

# tok = AutoTokenizer.from_pretrained(BASE, use_fast=True)
# tok.pad_token = tok.eos_token

# def to_text(ex):
#     ins = ex["instruction"].strip()
#     inp = (ex.get("input") or "").strip()
#     out = ex["output"].strip()
#     if inp:
#         return f"### Instruction:\n{ins}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
#     return f"### Instruction:\n{ins}\n\n### Response:\n{out}"

# ds = load_dataset("json", data_files="data/faq_ft.jsonl")["train"]
# ds = ds.map(lambda ex: {"text": to_text(ex)})

# model = AutoModelForCausalLM.from_pretrained(BASE)
# lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
# model = get_peft_model(model, lora)

# args = TrainingArguments(
#     output_dir=OUT,
#     num_train_epochs=1,
#     per_device_train_batch_size=2,
#     gradient_accumulation_steps=16,
#     learning_rate=2e-4,
#     logging_steps=10,
#     save_strategy="epoch",
#     fp16=False, bf16=False
# )

# trainer = SFTTrainer(
#     model=model,
#     tokenizer=tok,
#     train_dataset=ds,
#     dataset_text_field="text",
#     max_seq_length=512,
#     args=args,
# )
# trainer.train()
# trainer.model.save_pretrained(OUT)
# tok.save_pretrained(OUT)
# print(f"Saved LoRA adapters to {OUT}")
