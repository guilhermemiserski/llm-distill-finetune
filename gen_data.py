"""Passo 1 — Claude (professor) gera um dataset sintético e balanceado em PT-BR.

Uso: python gen_data.py --n 600
"""
import argparse
import json
import os
import random
from pathlib import Path

import anthropic
from pydantic import BaseModel

from common import CATEGORIAS, SENTIMENTOS, URGENCIAS, Label

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
BATCH = 20


class Exemplo(Label):
    mensagem: str


class Lote(BaseModel):
    exemplos: list[Exemplo]


INSTRUCOES = """Gere mensagens REALISTAS que clientes enviam ao suporte de um e-commerce brasileiro.
Varie o tom (formal, gírias, erros de digitação, caixa alta), o tamanho (de 5 a 60 palavras) e os produtos.
Não use nomes reais de empresas. Gere exatamente um exemplo para cada linha abaixo, respeitando os rótulos:

"""

client = anthropic.Anthropic()


def gerar_lote(rng: random.Random) -> list[Exemplo]:
    # Sorteamos os rótulos ANTES de pedir o texto: assim o dataset sai balanceado
    # em vez de refletir o viés do modelo (que adoraria gerar só "entrega atrasada").
    alvos = [(rng.choice(CATEGORIAS), rng.choice(URGENCIAS), rng.choice(SENTIMENTOS)) for _ in range(BATCH)]
    linhas = "\n".join(f"{i + 1}. categoria={c}, urgencia={u}, sentimento={s}" for i, (c, u, s) in enumerate(alvos))
    r = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_format=Lote,  # structured output: a resposta já vem validada pelo Pydantic
        messages=[{"role": "user", "content": INSTRUCOES + linhas}],
    )
    if r.stop_reason != "end_turn" or r.parsed_output is None:
        print(f"lote descartado (stop_reason={r.stop_reason})")
        return []
    return r.parsed_output.exemplos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    vistos, dados = set(), []
    while len(dados) < args.n:
        for ex in gerar_lote(rng):
            chave = ex.mensagem.strip().lower()
            if chave not in vistos:  # dedupe barato: duplicata vazaria do treino para o teste
                vistos.add(chave)
                dados.append(ex.model_dump())
        print(f"{len(dados)}/{args.n}")

    rng.shuffle(dados)
    corte = int(len(dados) * args.test_frac)
    Path("data").mkdir(exist_ok=True)
    for nome, parte in (("test", dados[:corte]), ("train", dados[corte:])):
        with open(f"data/{nome}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in parte)
        print(f"data/{nome}.jsonl: {len(parte)} exemplos")


if __name__ == "__main__":
    main()
