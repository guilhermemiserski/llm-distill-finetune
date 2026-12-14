<div align="center">

# 🧪 LLM Distill & Fine-tune

**Um LLM gigante ensina um modelo de 0.5B a classificar tickets de suporte em PT-BR, rodando numa GPU grátis.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗_Transformers-TRL_+_PEFT-FFD21E)
![QLoRA](https://img.shields.io/badge/QLoRA-4bit-8A2BE2)
![Claude](https://img.shields.io/badge/Claude-Opus_5.5-D97757)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## 💡 A ideia

Mandar cada ticket de suporte para um modelo de fronteira custa dinheiro e tempo. Mas para uma tarefa **estreita e bem definida** um modelo minúsculo, depois de treinado, chega perto do grandão e roda em qualquer lugar.

Este repositório implementa o pipeline de **destilação de conhecimento** que as empresas estão usando em produção:

```mermaid
flowchart LR
    A[🧠 Claude<br/>professor] -->|gera 600 exemplos<br/>rotulados e balanceados| B[(dataset<br/>sintético)]
    B -->|QLoRA · TRL| C[🐣 Qwen2.5-0.5B<br/>aluno]
    C --> D{📊 avaliação<br/>base vs fine-tuned}
```

**Tarefa:** dada uma mensagem de cliente, devolver um JSON:

```json
// "PELO AMOR DE DEUS meu pedido era pra ter chegado semana passada e nada!!"
{"categoria": "entrega", "urgencia": "alta", "sentimento": "negativo"}
```

## 🚀 Como rodar

> 💻 Sem GPU? Abra um notebook no [Google Colab](https://colab.research.google.com/), escolha *Runtime → T4 GPU* e rode os mesmos comandos com `!` na frente.

```bash
git clone https://github.com/guilhermemiserski/llm-distill-finetune && cd llm-distill-finetune
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

python gen_data.py --n 600   # 1. professor gera os dados   (~30 chamadas de API)
python train.py              # 2. treina o aluno com QLoRA   (~10 min numa T4)
python evaluate.py           # 3. compara antes x depois
```

## 📊 Resultados

Saída de `evaluate.py` (preencha com a sua execução):

| métrica | base | fine-tuned |
|---|---|---|
| JSON válido | — | — |
| categoria | — | — |
| urgência | — | — |
| sentimento | — | — |
| **tudo certo** | — | — |

> O modelo base costuma errar o formato e inventar categorias. O fine-tunado aprende o formato e o vocabulário de rótulos já na primeira época.

## 🗂️ Estrutura

```
common.py      # schema (Pydantic + Literal) e o prompt: fonte única de verdade
gen_data.py    # geração de dados sintéticos com structured outputs
train.py       # QLoRA com TRL SFTTrainer + PEFT
evaluate.py    # métricas por campo, base vs adaptador
```

## 🧠 O que você aprende lendo este código

| Conceito | Onde ver | Por que importa |
|---|---|---|
| **Destilação / dados sintéticos** | `gen_data.py` | Como usar um LLM grande para criar dados de treino quando você não tem dados rotulados. |
| **Balanceamento por construção** | `gerar_lote()` | Os rótulos são sorteados *antes* do texto. Se o modelo escolhesse, o dataset herdaria o viés dele. |
| **Structured outputs** | `client.beta.messages.parse(output_format=Lote)` | A resposta do LLM já chega como objeto Pydantic validado. Sem regex, sem `json.loads` torcendo para dar certo. |
| **Fallback de modelo** | `fallbacks="default"` | Se o modelo principal recusar, a API refaz a chamada em outro modelo sem você escrever retry. |
| **QLoRA** | `BitsAndBytesConfig` + `LoraConfig` | Base congelada em 4 bits (NF4) + adaptadores pequenos treináveis: fine-tuning de LLM com 6 GB de VRAM. |
| **Loss só na resposta** | formato `prompt`/`completion` em `train.py` | O modelo aprende a *responder* em vez de decorar o system prompt. |
| **Hiperparâmetros de LoRA** | `r`, `lora_alpha`, `target_modules="all-linear"`, `lr=2e-4` | Valores de partida usados pela comunidade e o motivo de cada um. |
| **Adaptadores plugáveis** | `PeftModel.from_pretrained` | O mesmo modelo base avaliado com e sem o adaptador de ~35 MB. |
| **Avaliação honesta** | `evaluate.py` | Decodificação greedy, taxa de JSON válido e acurácia por campo, não só "parece bom". |
| **Consistência treino/inferência** | `common.py` | Prompt diferente entre treino e produção é um bug silencioso clássico. |

## ⚠️ Limitações (de propósito)

- Os rótulos de teste também vêm do Claude: medimos **o quanto o aluno imita o professor**, não a verdade absoluta. Para produção, rotule à mão umas 100 mensagens reais.
- Dataset pequeno (600). Os ganhos crescem com mais dados e mais diversidade.

## 🔭 Próximos passos

- [ ] Comparar com a acurácia do próprio professor num conjunto rotulado por humanos
- [ ] Fazer merge do adaptador e exportar para GGUF (rodar no `llama.cpp` / Ollama)
- [ ] Testar DPO com pares (resposta boa, resposta ruim)
- [ ] Publicar o adaptador no Hugging Face Hub

## 📄 Licença

MIT
