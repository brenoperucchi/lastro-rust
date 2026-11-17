# Unidade A: rascunho fixo (menos aloca/sobe/baixa/sync por token) (17/11/2026)

Janela única na RTX 5090 (08:02 a 08:09, rc 0) pelo envelope `janela-gpu-strata.sh`, teto 720 s (envelope 780 s). Strata religado: active desde 08:09:37, NRestarts=0, GPU vazia antes de religar. Critério `CRITERIO.md` (2ea1587f) congelado antes dos dados, commit ca383e0, revisões 271 a 273 (APPROVE x2 na 273). Resultado: `resultado-20261117-080138/` (validade-a.txt VALIDA; saída do analisador em `veredito-a.txt`).

## Resultado: SUCESSO

`LASTRO_RASCUNHO=fixo` contra `ref` (padrão), média dos 3 prompts pequenos no decode: 18,750 para 14,633 ms/passo, ganho agregado 1,281x (meta 1,08x); por prompt p2 1,277x, p4 1,288x, p1 1,279x (piso 1,04x). Economia de 4,117 ms por passo. O ganho ambicioso de 1,15x (só relato) foi atingido. Prefill sem regressão: pequenos 1,116x e p3 1,084x (mínimo 0,95).

Corretude: C1 a C4 aprovadas pelo analisador (limites contra dump, cruzado ref x fixo, ids, VRAM de pico <= 12 GiB). Nos 10 pedidos fixo a saída é igual bit a bit à do ref (relato, não exigido).

Operações de GPU por token de decode (p2): ref 1979 (972 kernels, 372 aloca, 262 sobe, 333 baixa, 40 sync); fixo 1447 (972 kernels, 0 aloca, 182 sobe, 253 baixa, 40 sync). Os mesmos 972 kernels.

## Registro dos achados P3 da revisão 271 (não bloqueiam)

3. As cópias usam memória do host paginável: pela semântica da CUDA, o DtoH para memória paginável bloqueia e o HtoD faz sync da stream. Os cortes de `sobe`/`baixa` valem na contagem do perfil; o ganho físico deles pode ser menor que o da contagem. O corte de alocação é real. Candidato seguinte: buffer pinned fixo no rascunho para as descidas por camada.
4. Divergência de chave efetiva vira REPROVA no teste, e o critério a classifica como SEM PROVA; risco baixo (a janela remove as variáveis do ambiente) e a tabela grava os literais v2a/v2a/grade.
5. "fixo: nenhuma alocação" vale só para a categoria `aloca` do perfil com os experts no caminho grade; o embedding ainda aloca dentro da subida e o laço de experts (fora do grade) ainda zera `acc_a`.

## Decisões que ficam com o Breno
- Padrão: `ref` segue o padrão. Se for trocar para `fixo`, decidir o escopo (motor inteiro, só o Lastro ou só o servidor). Sem push sem aval.
- Próxima frente: re-perfil com `fixo` para ver o que sobra de G3 e se B (cópia de experts e cache, que domina o prefill) passa a valer.

Não testado: outros modelos, outros prompts além dos três pequenos e do p3, e efeito físico isolado de cada corte.
