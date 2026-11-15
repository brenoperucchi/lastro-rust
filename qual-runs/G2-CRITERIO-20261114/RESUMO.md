# G2: critério de aceitação congelado (14/11/2026)

Congelado ANTES de qualquer rodada do motor em p3 ou p4. Nada rodou em GPU (`CUDA_VISIBLE_DEVICES=` vazio em tudo), nada em Strata, ssh ou 5090. Sem commit nem push.

## O que foi feito
1. **Prompt p4** (`qual-runs/G1-REFERENCIA-20261114/prompts/p4-final.txt`, sha256 `d1e3b315…99f1`): português, assunto novo (fotossíntese), 37 tokens no tokenizador do Groot (`llama-tokenize`), logo prefill < 64 e n_kv < 512. Escrito uma vez e congelado; o texto não foi reescrito depois de ver tokens ou geração.
2. **Emulado em p2.** O emulado NÃO fechava no p2 (53 tokens): erro de l_out até 0,22 a partir da camada 15, token 16 (e 26). Achado pelo teacher forcing por operador contra um dump extra do llama.cpp (Q, K, V e attn_pregate da camada 15, em pasta de trabalho fora do repositório). Dois ajustes de emulação, só no modo emulado, em `rust/moe-rt/src/qwen35.rs` (o F32 não mudou):
   - `rope_aplica(..., emulado)`: o GCC contrai `x0*c - x1*s` e `x0*s + x1*c` em FMA no `rotate_pairs` do ggml (`x0.mul_add(c, -(x1*s))` e `x0.mul_add(s, x1*c)`); a variante foi escolhida testando as 4 combinações contra o Q do dump (só esta dá 0 diferenças). O p1 passava por sorte (o arredondamento para F16 esconde 1 ulp na maioria dos elementos).
   - `fa_f16_ggml`: `S = S*ms + vs` também vira FMA (`s_soma.mul_add(ms, vs)`).
   Depois disso o emulado dá **erro exatamente 0** em l_out das 40 camadas, result_norm, logits e roteamento, nos 5 passos de p1 e de p2. `tests/qwen35_camadas` 12 ok, `tests/qwen35_modelo` 8 ok, `--lib quant` 8 ok.
3. **Desvio (ii)(b)** (`desvio-ii-b.tsv`, mais `-detalhe.tsv`, `-roteamento.tsv` e `-emulado-contra-dump.txt`): `tests/qwen35_desvio.rs`, F32 contra emulado, mesma sequência forçada, L2 relativo do tensor inteiro do passo por camada, máximo sobre os 5 passos e sobre p1 e p2; mesmo teste valida o emulado contra os dumps de p1 e p2 (assert de erro 0). Reproduzido duas vezes: TSVs idênticos byte a byte.
4. **`criterio.txt`** com métricas, limites, constantes justificadas, regra do logit, reprovações, o que fica de fora (a sanidade do G2b) e a decisão a registrar da geração livre (item 3 do plano).
5. **Analisador** `analisa-g2.py` (aplica o criterio.txt; PASSA/REPROVA por camada e global; códigos 0/3/4) e `test-analisa-g2.py`: verificações (ver a saída do teste), com controles negativos sintéticos (NaN e Inf, camada acima do limite, argmax fora da regra, limite recalculado errado, critério e tabela adulterados, emulado estrito, tempo, geração livre, forma e arquivo) e a folga em p1 e p2.
6. **Referência p4** (llama.cpp CPU, build do G-1, `g1-rodada2.sh`, `-ngl 0 -t 16`): dump completo de 4 passos (cobertura 0 falhas) em `~/.cache/lastro-testes/g1-p4` e dump só de logits de 15 passos em `g1-p4-livre16` (16 ids). Ids em `qual-runs/G1-REFERENCIA-20261114/resultados/ids-p4.txt` e `ids-p4-livre16.txt`; digests em `digests-referencia.txt`. Os dumps não foram abertos além de `cobertura.py` e dos ids que o próprio `g1-dump` grava.
7. **`CRITERIO.sha256`**: sha256 de tudo que o critério congela (conferir da raiz do repositório: `sha256sum -c qual-runs/G2-CRITERIO-20261114/CRITERIO.sha256`).

## Constantes (de engenharia, escolhidas antes de qualquer rodada final)
`limite(N) = max(atol, k * ruído_efetivo(N)) + k2 * desvio(N)`, com `atol = 1e-6`, `k = 1`, `k2 = 2`; ruído_efetivo(N) = ruído oficial v2 (L2 relativo de l_out) da camada max(N, 26); desvio(N) da tabela. Limite dos logits: mesma fórmula com o ruído oficial dos logits (0,0350756895) e o desvio dos logits (0,0764). Regra do logit: argmax diferente só se as margens top1-top2 do llama.cpp e do motor forem ≤ 2 × 0,620213509 = 1,2404. Tetos de tempo: 1,0 s/token no F32 e 4,0 s/token no emulado.
Limites resultantes: de ~0,067 (camada 0) a ~0,25 (camada 39); logits 0,188.

## Resultado do analisador em p1 e p2 (calibração; folga, não validação)
F32 contra llama.cpp PASSA nas 40 camadas e nos logits em p1 e p2; maior razão L2/limite = 0,496 (esperado: o motor é igual ao desvio medido, então a razão é ≤ ~0,5 por construção). No p1 o argmax do passo 0 diverge (264 contra 11751, margens 0,042 e 0,135) e é aceito pela regra do logit. Roteamento F32: 81 de 356 tokens-camada diferentes no p1 e 708 de 2228 no p2 (só relatado). Emulado: estrito passa (erro 0). Tempo: ~0,10 s/token (F32), ~0,42 (emulado).

## Correções da revisão 209 (feitas depois do congelamento inicial, ainda antes de qualquer rodada em p3/p4)
- `analisa-g2.py`: top-k obrigatório nos dois modos (ausente, tipo, tamanho, largura != 8, tokens, ids repetidos ou fora de [0,128) = SEM PROVA; emulado exige total > 0); `ids.txt` validado (passos contíguos, exatamente 5 na forçada e 16 na livre, campos finitos, top1 >= top2, margem coerente com tolerância de serialização 1e-3, argmax/top1 coerentes com os logits); `tempos.txt` por passo (tokens e segundos válidos, sem duplicata; válido e lento continua REPROVA); deriva com norma de referência zero = inf se o motor não for zero; ALERTA DE DERIVA pré-registrado (não reprova).
- `criterio.txt`: item (v) dos limites da justificativa (o desvio embute o caminho F32 sob teste), seção 2.6 (alerta), 5.8 (validações), constantes novas `@N_PASSOS`, `@N_EXPERTS`, `@TOL_SERIALIZACAO_IDS`, `@DERIVA_FAIXA_ALERTA`, `@DERIVA_RAZAO_MEDIA`. A checagem camada a camada com entrada do dump ficou como pergunta 5 em `.herdr/PERGUNTAS-AO-BRENO-FASE-A-20261114.md`.
- `qwen35.rs`: `emulado` separado de `kv_f16` (`usa_modo_emulado` liga as duas; `usa_kv_f16` liga só o arredondamento do cache). Desvio regerado: TSVs idênticos byte a byte. Teste novo `kv_f16_sozinho_nao_liga_o_emulado`.
- Ressalva do alerta (a): o erro por token já passa de limite(N) em p2 em alguns tokens, então o alerta pode disparar em p3 sem defeito; ele pede decisão do Breno, não reprova.

## Limites e o que NÃO foi feito
- **Não** rodei o motor em p3 nem p4; **não** comparei nada com os dumps de p3 e p4. A folga mostrada em p1 e p2 vem da fórmula e não prova que p3 (≈2,2 mil tokens) ou p4 passem: o ruído e o desvio vieram de contextos de até 57 tokens e o critério não tem termo de contexto. Se p3 reprovar por deriva, vale o REPROVA e o número é relatado; mudar constante exige critério novo com aval do Breno.
- O ruído efetivo das camadas 0 a 24 usa o da camada 26 (a calibração só mediu ruído de backend nas camadas da GPU). Nessas camadas o k2 × desvio domina (26 a 119 vezes o ruído da 26).
- O teste final (que roda o motor em p3 e p4, grava os dumps em formato g1-dump e chama o analisador) **não existe ainda**; só a função `grava_dump_motor` de `tests/qwen35_desvio.rs`, hoje usada em p1 e p2 (saída em `$LASTRO_G2_MOTOR_SAIDA`). O analisador exige `tempos.txt` e `ids.txt` do motor nesse formato.
- A decisão da geração livre (N = 16 em p4, divergência só vale como quase-empate pela regra do logit, p3 só prefill mais 4 passos) está registrada no critério, seção 7, e precisa do aval do Breno.
- O comentário de cabeçalho de `tests/qwen35_modelo.rs` ainda diz que p2 e p3 são casos finais (p2 virou calibração); não alterei esse arquivo fora do escopo.
- `CRITERIO.sha256` inclui `src/qwen35.rs` e `src/qwen35_modelo.rs`: se o motor mudar, o desvio precisa ser regerado e o critério reaberto.
- Dependências para reproduzir: modelo Groot Q8_0 (`GROOT_GGUF`), dumps `g1-p1`, `g1-p2` (e `g1-p3`, `g1-p4` para a rodada final) em `$TMPDIR`, build de referência CPU.

## Comandos
```
cd rust/moe-rt && . ~/.cache/lastro-testes/env-g1.sh && LASTRO_EXIGE_MODELOS=1 CUDA_VISIBLE_DEVICES= CARGO_TARGET_DIR=<alvo> TMPDIR=<tmp> \
  LASTRO_G2_DESVIO_SAIDA=<pasta> LASTRO_G2_MOTOR_SAIDA=<pasta> cargo test --release --test qwen35_desvio -- --test-threads=1
python3 -I -B qual-runs/G2-CRITERIO-20261114/gera-bloco-limites.py <RESULTADO.md do v2> qual-runs/G2-CRITERIO-20261114/desvio-ii-b.tsv   # bloco @ do criterio.txt
python3 -I -B qual-runs/G2-CRITERIO-20261114/test-analisa-g2.py                                                                         # LASTRO_EXIGE_MODELOS=1 exige a parte 2
python3 -I -B qual-runs/G2-CRITERIO-20261114/analisa-g2.py --criterio criterio.txt --desvio desvio-ii-b.tsv --ref <dump llama.cpp> --motor <dump motor> [--modo emulado] [--livre-ref ids-p4-livre16.txt --livre-motor <ids>] --deriva <tsv>
# referência p4 (da pasta qual-runs/G1-REFERENCIA-20261114, com o env do G-1):
./g1-rodada2.sh <saida>/g1-p4 prompts/p4-final.txt 4 ; G1_RE='result_output' ./g1-rodada2.sh <saida>/g1-p4-livre16 prompts/p4-final.txt 15
python3 -I -B cobertura.py <saida>/g1-p4 completo 4
```
