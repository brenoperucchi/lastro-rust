# G16 re-perfil do decode com `LASTRO_ENCADEIA=on`: critério de VALIDADE, escrito e com hash registrado ANTES de qualquer dado

Isto é uma MEDIDA de validade com regra fixa, não um critério de sucesso: a janela não "passa nem falha" por causa do ganho. Ela só pode ser VÁLIDA (e então o ranking dos gargalos vale e o próximo alvo é escolhido pela regra da seção 4) ou não. Não troca o padrão de nenhuma chave (`LASTRO_ENCADEIA` continua `ref`; `LASTRO_PERFIL_SEG` continua `off`) e não implementa a 4b. O motor, o modelo (Groot-19B-A3B Q8_0), o orçamento de 12 GiB, o cache de experts e os dumps do G-1 são os da G16 etapa 4. A placa é identificada por variável de ambiente local; nada de UUID, IP ou caminho de home vai ao repositório.

## 1. Vias, o que muda no código e o que NÃO muda

| via | `LASTRO_ENCADEIA` | `LASTRO_PERFIL_SEG` | demais chaves |
|---|---|---|---|
| `ref` | ref | off | rascunho fixo, cópia paralela (3 fios), denso v2a, experts v2a, agrupamento grade (os padrões vigentes) |
| `sem` | on | off | as mesmas |
| `com` | on | on | as mesmas |

- O código novo é `rust/moe-rt/src/perfil_seg.rs` (chave, contadores atômicos, `inicia`, `tipo`, `marca`, `termina`) mais 15 linhas de chamada em `modelo_gpu.rs`, `camada_gpu.rs` e `moe_gpu.rs`, cada uma numa linha própria que começa em `crate::perfil_seg::`. Tirando essas linhas, o código de produção desses três arquivos tem o mesmo hash FNV-1a do HEAD 485e2f0 (teste de fontes `tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao`, constantes `HASH_CAMADA_ORIGINAL`, `HASH_MOE_ORIGINAL` e `HASH_MODELO_ORIGINAL`). Logo nenhum lançamento, ordem de redução, espera ou cópia muda; com `ref` e com `on` sem a chave o comportamento é o de antes.
- A chave é lida UMA vez por passo (`ModeloGpu::token`), só liga em decode com logits e com `LASTRO_ENCADEIA=on`; valor inválido é erro. O harness fixa as chaves por pedido e `LASTRO_PERFIL_SEG` não pode estar no ambiente.
- Cada fronteira marcada já é o fim de um trecho que espera a stream (ou de uma etapa só de host): o tempo entre duas marcas é a parede real do trecho, sem nenhuma espera extra. Eventos CUDA por segmento NÃO entram nesta unidade.
- 12 segmentos em 20 pares gravados (tipo, segmento): 8 do GDN (`mixer_fim`, `pos_mixer`, `roteador`, `topk`, `cache_h2d`, `s3`, `host_moe`, `host_camada`), 10 da atenção (esses mais `atn_qkv` e `atn_nucleo`) e 2 fora das camadas (`embedding`, `cauda`).

## 2. Corretude, declarada ANTES dos dados

Quatro prompts do G-1: p2 (53 tokens), p4 (37), p1 (5), p3 (2.217). Passos 1 a 4 forçados com o argmax do dump; os prompts pequenos têm 16 passos de decode, o p3 tem 4.

- C1, contra o dump, em TODO pedido de TODA via: os limites D da G4d2 sem ampliação. Falha em qualquer pedido (campo `falhas` diferente de zero) = REPROVA.
- C2, bit a bit: em TODO pedido das vias `sem` e `com`, os ids gerados e o hash de TODOS os logits do pedido são IGUAIS aos do primeiro pedido (`ref` descartado) do MESMO prompt, recalculado das tabelas (o campo `igual_ref_bit_a_bit` do teste tem de concordar). Qualquer diferença = REPROVA.
- C4: VRAM de pico do processo <= 12 GiB nominais (12.884.901.888 B, 12,885 GB). Acima = REPROVA.
- Contagens de cache IGUAIS entre `sem` e `com` nos pedidos medidos de cada prompt (`dispositivo_bytes_copiados`, `dispositivo_copias`, `cache_hits`, `cache_misses`, `cache_bypass`, `cache_despejos`): primeiro os dois `sem` medidos têm de concordar entre si (senão NAO DECIDE, cache não estacionário); só se concordam e `com` difere é REPROVA (a chave do perfil mexeu no cache).
- Prova de caminho (SEM PROVA se divergir), em TODO pedido: cópia paralela com todos os pedaços divididos entre os 3 fios; rascunho fixo e agrupamento em grade com `(n + d) x 40` chamadas; passos de encadeia `(passos do modelo) x 40` mais uma cauda por chamada de logits, em `ref` na via `ref` e em `on` nas vias `sem` e `com`.
- Cronômetro (SEM PROVA se divergir): em `ref` e `sem` TODOS os contadores são zero (a chave ausente é desligada, a prova de que `sem` não mede); em `com`, `perfil_passos` = passos de decode do pedido, camadas GDN = 30 x passos, camadas de atenção = 10 x passos, nenhum tempo em par (tipo, seg) inexistente, NENHUM dos 20 pares com zero (segmento sem marca = instrumentação ausente), e soma dos trechos <= parede interna do cronômetro <= parede do harness (soma dos ms dos passos de decode). A tabela de segmentos tem exatamente os 20 pares, na ordem, com inteiros, e a soma dela é `perfil_soma_ns` do resumo.

## 3. Validade da janela (aplicada por `analisa-g16p.py`)

Aritmética das fronteiras: toda comparação de decisão (3,0%, 15%, 5,0%, 8%, 0,5 ponto percentual) é feita em frações exatas (`Fraction`) sobre os decimais persistidos nas tabelas (medianas com 4 casas) e contagens inteiras, nunca em ponto flutuante; float só aparece no relato. Operadores inalterados: 3,0%, 15%, 5,0% e 8% passam exatamente na fronteira (só acima falha); o empate exige diferença estritamente menor que 0,5 ponto percentual (exatamente 0,5 é ALVO).

Janela única (envelope do Strata; teto de 840 s para as duas etapas juntas, máximo aceito 1.000 s; envelope com `--teto 900`), duas etapas na ordem: (1) SEGURANÇA, antes de qualquer medida: os 4 testes de GPU de `rust/moe-rt/tests/encadeia_gpu.rs` (filtro positivo `gpu_encadeia_`, exatamente 4 listados e 4 executados e passados, "12 filtered out", teto de 300 s; falha = SEM PROVA e as medidas não rodam), porque a instrumentação toca o caminho `on`; (2) o teste `gpu_g16p_integra`.

Roteiro de 24 pedidos. p2, p4 e p1 (7 pedidos cada): `ref` (descartado, é a REFERÊNCIA bit a bit), `sem` e `com` DESCARTADOS (JIT, página fria, cache frio, pool), depois, MEDIDOS: `sem`, `com`, `com`, `sem` (duas medidas por via, ordem palindrômica). p3 (3 pedidos, 4 passos): `ref` (descartado, referência), `sem` e `com` medidos (uma medida por via; só relato).

Definições: `M(prompt, via)` = média das duas `decode_mediana_ms` dos pedidos medidos. Parede do passo = soma dos ms dos passos de decode medidos pelo harness. Soma dos trechos = soma dos 20 pares do cronômetro. Parcela não atribuída = (parede - soma) / parede.

| limite de validade | valor |
|---|---|
| overhead da medição, `M(com)/M(sem) - 1`, em CADA UM de p2, p4 e p1 | <= 3,0% (3,0% passa) |
| parcela não atribuída, em CADA UM de p2, p4 e p1 (média das duas medidas `com`) | <= 15% (15% passa) |
| dispersão das duas medidas de uma via (`sem`, `com`) em p2, p4 e p1 | <= 5,0% da média (5,0% passa) |

Classes, nesta ordem (só com validade da mesma execução: `validade-g16p.txt` com a primeira linha `G16P-VALIDADE v1`, `estado=VALIDA`, `rc=0`, `veredito=VALIDO`, `seguranca=OK`, os hashes das três tabelas iguais e a última linha `FIM-VALIDADE`; senão SEM PROVA, e `veredito=REPROVA` do teste vira REPROVA):
1. SEM PROVA (estrutura): tabelas ausentes, ilegíveis, com célula não numérica, NaN, não inteira onde deve ser inteira ou negativa, sem os 24 pedidos, roteiro diferente do congelado, chaves efetivas diferentes de v2a, v2a e grade, fios diferentes de 3 fios, pedidos declarados diferentes de 24 pedidos, tabela de segmentos fora dos 20 pares, contadores do cronômetro fora da seção 2.
2. REPROVA: C1 ou C2 falhou em qualquer pedido; ou C4; ou as contagens de cache que deviam ser iguais diferem (só quando os `sem` concordam).
3. SEM PROVA (caminho): contadores de caminho ou de passos de encadeia diferentes do esperado.
4. NAO DECIDE: referência não reprodutível (bandeiras do teste falsas) ou os `sem` medidos de um prompt discordam entre si nas contagens de cache.
5. SEM PROVA (janela inválida): as duas medidas de uma via em um prompt pequeno diferem mais de 5,0% da média.
6. SEM PROVA (medição perturba): overhead acima de 3,0% em qualquer um de p2, p4 e p1.
7. SEM PROVA (parcela não atribuída): acima de 15% em qualquer um de p2, p4 e p1.
8. VALIDA: corretude ok (saída bit a bit igual ao `ref` em todos os pedidos), as três provas acima ok. Só aqui o analisador calcula o ranking e aplica a regra da seção 4.

## 4. Ranking e escolha do próximo alvo (regra fixada antes dos dados)

O ranking usa as 4 medidas `com` de p2 e p4 (os prompts da meta da etapa 4); p1 e p3 só entram como relato. Parcela de um grupo = soma dos ns dos seus pares dividida pela soma das paredes do harness. Os 7 grupos acionáveis e a unidade candidata de cada um:

| grupo | pares (tipo/segmento) | unidade candidata |
|---|---|---|
| `atencao` | atn/atn_qkv, atn/atn_nucleo, atn/mixer_fim | 4b: `le_att_porta` (24 para 19 esperas por camada de atenção) e fusão das projeções q/k/v |
| `mixer_gdn` | gdn/mixer_fim | fusão H3 dos kernels do S1 do GDN |
| `roteador_topk` | gdn e atn: roteador, topk | top-k e softmax na GPU junto do roteador |
| `cache_h2d` | gdn e atn: cache_h2d | cópias H2D do cache sobrepostas ao S1 e ao roteador (prefetch) |
| `s3_kernels` | gdn e atn: s3 | fusão H3 e/ou grafo H2 dos kernels do S3 |
| `residual_host` | gdn e atn: pos_mixer, host_moe, host_camada | soma residual e norma pós-mixer na GPU |
| `cauda` | tok/cauda | fusão da norma final com a cabeça |

`tok/embedding` (host) fica fora dos grupos. Regras, nesta ordem:
- SEM ALVO DOMINANTE: nenhum trecho (par tipo/segmento acionável) passa de 8% do passo.
- ALVO EMPATADO: o 1º e o 2º grupos ficam a menos de 0,5 ponto percentual um do outro; o relatório lista os dois.
- ALVO: o grupo de maior parcela (desempate pelo nome). O relatório lista os 3 maiores grupos com a parcela, os ms/token, o ganho teórico se a parcela fosse eliminada (`1 / (1 - parcela)`) e a unidade candidata de cada um, mais a parcela não atribuída e os 8 maiores pares em ms/token e ms por camada.

A decisão de ir para a unidade candidata é do coordenador; o analisador só aponta.

## 5. O que NÃO se conclui

- Nada sobre outros prompts além de p1 a p4 do G-1, contextos acima de 2.217 tokens ou outra placa.
- O ranking é de parede por trecho (GPU + espera + host), não de tempo de GPU por kernel; um trecho misto não é separado em GPU e host.
- Não decide o padrão de `LASTRO_ENCADEIA` nem de `LASTRO_PERFIL_SEG`, grafo CUDA (H2), fusão (H3) ou a 4b.

## 6. Janela e invariantes

`janela-g16p.sh` é o `janela-g16e4.sh` com o teste `gpu_g16p_integra` (filtro exato listando exatamente um teste no binário REAL) e três tabelas: confere o hash do que foi congelado, a placa (compute 12.0, memória total >= 30000 MiB), a GPU vazia, a base de memória, os dumps do G-1 (contra `DUMP-AB.sha256` da AB-JUNTAS-20261118); roda cada etapa com `timeout --foreground`; sonda a lista de processos a 1 Hz; encerra o que subiu; sanea o log; escreve `validade-g16p.txt` por último. Uma execução por pasta de saída. `lanca-g16p.sh` copia só o que o `CONGELADO.sha256` lista, compila sem GPU e roda o preflight antes do envelope. Se qualquer arquivo do `CONGELADO.sha256` mudar, o manifesto é regerado e o `test-janela-g16p.sh` e os mutantes são repetidos.
