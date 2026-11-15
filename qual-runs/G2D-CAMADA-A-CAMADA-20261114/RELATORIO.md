# G2d: checagem camada a camada do motor F32 com entrada do dump (14/11/2026)

## O que foi feito
Critério novo (`criterio.txt`, v2), analisador (`analisa-g2d.py`), teste do motor (`rust/moe-rt/tests/qwen35_camada_f32.rs`) e testes sintéticos do analisador (33 casos, 0 falhas). O motor F32 roda uma camada por vez, com a entrada de cada token tirada do dump do llama.cpp, sem efeito cascata. O limite por camada sai só de p1 e p2: `max(1e-6, 2 x maior L2 por token sem troca de expert)`, entre 0,0105 e 0,0449. A v1 foi congelada antes de p3 e p4; a v2 acrescenta a regra 4.5 (só p4) e o item 3.5 (vii), foi congelada antes de p4 e depois de p3. Constantes `@` e limites idênticos aos da v1. Bytes originais da v1 preservados em `criterio-v1.txt`, `analisa-g2d-v1.py`, `test-analisa-g2d-v1.py` e `CRITERIO-v1.sha256.original`.

## Resultados
- p1 e p2 (calibração): PASSA, maior razão erro/limite 0,500 (propriedade da fórmula, não validação). Com `--regra-token` também PASSA.
- p3 (execução única de diagnóstico, 2217 tokens, sob a v1): PASSA, maior razão 0,659 (camada 23). Máximo por token sem troca cerca de 0,02 em todas as faixas de posição, inclusive 1024-2047. Alerta de deriva: não. Trocas de expert 2641 de 86624 (3,0%). Sob a regra 4.5, só como relato, nenhuma camada violaria. Não explica a deriva do G2 como erro local de camada; leitura final é do Breno.
- p4: não rodado, cego.

## Decisões registradas
- Decidido por delegação de 14/11, item 1: checagem camada a camada incluída, regra 4.5 por token no p4 (só p4), K3 = 2.
- Item 4 da delegação: este relatório registra essas escolhas; p3 foi rodado depois do congelamento da v1 e antes da revisão nível 2, com leitura adotada de que a revisão é exigida antes do p4.
