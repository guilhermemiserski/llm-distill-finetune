"""Coisas compartilhadas entre geração, treino e avaliação: o schema e o formato do prompt.

Treino e avaliação PRECISAM usar exatamente o mesmo prompt — por isso ele mora aqui.
"""
import json
from typing import Literal, get_args

from pydantic import BaseModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

Categoria = Literal["cobranca", "entrega", "defeito", "cancelamento", "acesso_conta", "duvida_produto"]
Urgencia = Literal["baixa", "media", "alta"]
Sentimento = Literal["negativo", "neutro", "positivo"]

CATEGORIAS, URGENCIAS, SENTIMENTOS = get_args(Categoria), get_args(Urgencia), get_args(Sentimento)
FIELDS = ("categoria", "urgencia", "sentimento")


class Label(BaseModel):
    categoria: Categoria
    urgencia: Urgencia
    sentimento: Sentimento


SYSTEM = (
    "Você classifica mensagens de clientes de um e-commerce brasileiro. "
    "Responda APENAS um JSON com as chaves categoria, urgencia e sentimento.\n"
    f"categoria: {', '.join(CATEGORIAS)}\n"
    f"urgencia: {', '.join(URGENCIAS)}\n"
    f"sentimento: {', '.join(SENTIMENTOS)}"
)


def prompt(mensagem: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": mensagem}]


def answer(ex: dict) -> str:
    return json.dumps({k: ex[k] for k in FIELDS}, ensure_ascii=False)
