"""Passo 3 — compara o modelo base com o fine-tunado no conjunto de teste.

Uso: python evaluate.py [--limit 100]
"""
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE_MODEL, FIELDS, prompt


def parse_json(text: str) -> dict | None:
    """Extrai o primeiro objeto JSON da saída; modelos pequenos adoram enfeitar a resposta."""
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:  # cobre tanto "sem chaves" quanto JSONDecodeError
        return None


@torch.no_grad()
def predict(model, tok, mensagem: str) -> str:
    enc = tok.apply_chat_template(prompt(mensagem), add_generation_prompt=True, return_tensors="pt", return_dict=True)
    enc = enc.to(model.device)
    out = model.generate(**enc, max_new_tokens=64, do_sample=False)  # greedy: avaliação determinística
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def score(model, tok, test: list[dict]) -> dict:
    hits = dict.fromkeys(FIELDS, 0)
    valid = exact = 0
    for ex in test:
        pred = parse_json(predict(model, tok, ex["mensagem"]))
        if pred is None:
            continue
        valid += 1
        ok = [pred.get(k) == ex[k] for k in FIELDS]
        exact += all(ok)
        for k, o in zip(FIELDS, ok):
            hits[k] += o
    n = len(test)
    return {"json_valido": valid / n, **{k: v / n for k, v in hits.items()}, "tudo_certo": exact / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    with open("data/test.jsonl", encoding="utf-8") as f:
        test = [json.loads(line) for line in f][: args.limit]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map="auto")

    base = score(model, tok, test)
    model = PeftModel.from_pretrained(model, "adapter")  # pluga o LoRA no mesmo modelo
    tuned = score(model, tok, test)

    print(f"\n{'métrica':<14}{'base':>8}{'fine-tuned':>12}")
    for k in base:
        print(f"{k:<14}{base[k]:>8.1%}{tuned[k]:>12.1%}")


if __name__ == "__main__":
    assert parse_json('Claro! {"categoria": "entrega"} espero ter ajudado') == {"categoria": "entrega"}
    assert parse_json("não sei") is None
    main()
