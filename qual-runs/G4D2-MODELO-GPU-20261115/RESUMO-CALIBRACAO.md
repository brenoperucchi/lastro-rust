# G4d2: resumo da calibração (CPU, sem GPU, só p1 e p2; gerada depois de `CRITERIO.md`, nada aqui o altera)

Fonte: `calib-bruta/calib-p1.tsv` e `calib-p2.tsv` (gerados por `g4d2_gera_referencia_cpu`, 15/11/2026, 65 s com o oráculo f64 dos dois casos), agregados por `agrega-calib.py` em `calib-g4d2-p1p2.tsv` (168 chaves). p4 só teve a referência CPU gravada (`REF.sha256`); nenhum número dele entrou. A regeneração das referências dos três casos com outro número de trabalhadores no oráculo deu os mesmos 9 sha256.

Limites que saem da fórmula do critério (`ATOL = 1e-6`, `ATOL_LOGIT = 1e-5`, `K_C = 8`, `K_D = 2`):

| operador | calibração (máximo p1, p2) | limite C (contra CPU) | limite D (contra dump) |
|---|---|---|---|
| `l_out` por camada | 3,4e-7 (camada 0) a 3,7e-6 (camada 34), contra o oráculo f64 | 2,7e-6 a 3,0e-5 (nenhum no piso) | só relato (CPU contra dump por camada: 0,096 a 0,39) |
| `probs_abs` por camada | 1,0e-7 a 7,7e-7 | 1,0e-6 (piso, 8 camadas) a 6,2e-6 | não usa |
| `result_norm` | f64 1,0e-6; dump 0,097 | 8,2e-6 | 0,194 |
| `logits` (L2) | f64 8,8e-7; dump 0,076 | 7,1e-6 | 0,153 |
| `logit_abs` | f64 1,4e-5; dump 1,17 | 1,1e-4 | 2,33 |
| `embedding` | dump 0 (bit a bit) | 0 (bit a bit contra o CPU) | 1,0e-6 (piso) |

Informativo: em 789 pares (token, camada) de p1 e p2 o conjunto de experts do CPU F32 encadeado difere do dump (o llama.cpp requantiza a ativação em Q8_0), e o argmax do CPU difere do dump em 1 dos 10 passos. Por isso o limite D é largo (a margem do dump que torna legal uma diferença de argmax é de até 4,7) e só pega erro grosso; o limite C é o que pega erro fino.
