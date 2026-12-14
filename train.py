"""Passo 2 — fine-tuning do aluno (Qwen2.5-0.5B) com QLoRA usando TRL.

Uso: python train.py            (GPU com ~6 GB já basta; Colab T4 grátis funciona)
"""
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from common import BASE_MODEL, answer, prompt

cuda = torch.cuda.is_available()
bf16 = cuda and torch.cuda.is_bf16_supported()

# Formato "prompt/completion" conversacional: o TRL calcula a loss SÓ nos tokens da
# resposta. O modelo aprende a responder, não a decorar o system prompt.
ds = load_dataset("json", data_files={"train": "data/train.jsonl", "test": "data/test.jsonl"})
ds = ds.map(
    lambda ex: {"prompt": prompt(ex["mensagem"]), "completion": [{"role": "assistant", "content": answer(ex)}]},
    remove_columns=ds["train"].column_names,
)

# QLoRA = pesos base congelados em 4 bits (NF4) + adaptadores LoRA treináveis em 16 bits.
quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
) if cuda else None  # ponytail: sem GPU treina em fp32 na CPU — lento, só para testar o pipeline

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=quant, device_map="auto" if cuda else None)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

lora = LoraConfig(
    r=16,                         # rank: capacidade do adaptador
    lora_alpha=32,                # escala (alpha/r = 2)
    lora_dropout=0.05,
    target_modules="all-linear",  # adapta atenção E MLP — melhor que só q/v
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir="out",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,  # batch efetivo = 16
    learning_rate=2e-4,             # LoRA aguenta LR bem maior que full fine-tuning
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    max_length=512,
    eval_strategy="epoch",
    logging_steps=10,
    save_strategy="no",
    bf16=bf16,
    fp16=cuda and not bf16,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    processing_class=tokenizer,
    peft_config=lora,
)
trainer.model.print_trainable_parameters()  # spoiler: < 2% dos parâmetros
trainer.train()
trainer.save_model("adapter")  # salva só o adaptador (~35 MB), não o modelo inteiro
print("adaptador salvo em ./adapter")
