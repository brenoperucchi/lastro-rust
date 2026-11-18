# A + B juntas: plano da janela de confirmação (preparação sem GPU)

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida de confirmação, não a troca do padrão. Pedido: decisão do Breno de 18/11/2026 13:29 (aprovou A e B como padrão, juntas, com uma janela curta de confirmação na RTX 5090 antes da troca). Esta etapa NÃO usou GPU.

## 1. Por que uma janela nova

A (`LASTRO_RASCUNHO=fixo`, decode 1,281x, `qual-runs/A-LANCAMENTOS-20261117/RELATORIO.md`) e B (`LASTRO_CACHE=paralelo`, 3 fios, prefill 1,225x e 1,315x, G1 0,65, `qual-runs/B-CACHE-EXPERTS-20261117/RELATORIO.md`) foram medidas cada uma com a outra em `ref`. Nunca rodaram juntas. Os dois relatórios deixam o "re-perfil com fixo e paralelo juntos" como pendência.

## 2. Interação entre as duas chaves (lida no código, sem GPU)

- `rascunho_fixo` (A): `moe_gpu.rs`, `camada_gpu.rs`, `atn_gpu.rs`, `modelo_gpu.rs` leem `rascunho_fixo::fixo()` por chamada. Em `fixo`, subidas no lugar (`sobe_em`), descidas diretas (`baixa_direta`, `baixa_varias`) e a tabela de 192 B do agrupamento enfileirada sem espera própria (`enfileira_em`, coberta pela espera do primeiro kernel da grade).
- `cache_copia` (B): `cache_experts.rs::copiar_para_device` lê `cache_copia::chave()` por cópia; em `paralelo` o `memcpy` mmap -> região pinned é dividido entre 3 fios (`PoolCopia`), e só depois vem o `cuMemcpyHtoDAsync` e o evento da região; o `pedir` termina em `cuStreamSynchronize`.
- Estado: cada chave tem o próprio `AtomicU8` e os próprios contadores (`CHAMADAS_*`, `PEDACOS_*`); nenhum buffer em comum. Os dois só compartilham a stream do `DispositivoCuda` e os núcleos do host.
- Ordem na stream: o `pedir` (que sincroniza a stream no fim) volta ANTES de `moe_gpu` enfileirar a tabela do `fixo`; portanto o `fixo` nunca enfileira entre o `HtoD` de uma região e o seu evento. A cópia paralela termina inteira (contador de pendentes em zero, Acquire/Release) antes do `HtoD` da região, igual ao `ref`.
- Conclusão: não há mudança de Rust a fazer, e não achei interação que mereça um teste de unidade novo sem GPU. O que sobra é a CPU: os 2 trabalhadores do pool giram até 20.000 vezes e dormem 1 ms; no decode quase não há faltas de cache, então o pool fica ocioso e dorme, mas o `fixo` espera descidas diretas (cuMemcpyDtoH) na thread do motor; se o giro dos trabalhadores atrapalhar, aparece como REGRIDE em `fixo/juntas` no decode (CRITERIO §3 e §4). Isso só a GPU responde.

## 3. Desenho da janela

Quatro braços na MESMA execução e sobre o MESMO modelo carregado (`ref`, `fixo`, `paralelo`, `juntas`), 40 pedidos mais 4 de contagem; o roteiro, os limites numéricos e a origem de cada um estão no CRITERIO §3. O custo vem do p3: ref descartado (cerca de 152 s), `juntas`, `paralelo` (cerca de 96 s) e ref medido (cerca de 127 s) somam por volta de 7,5 a 8 minutos; os pequenos e as contagens somam 2 a 3 minutos. Estimativa total de 9 a 11 minutos. Teto do teste 840 s (`AB_TETO`, máximo aceito 1.000 s) e envelope com `--teto 900`.

O que saiu do desenho para caber na janela: o `fixo` sozinho no p3 (economiza cerca de 2 minutos), as contagens de G1 da B (o mecanismo da B é provado aqui só pelos contadores de pedaços e bytes por pedido, e o ganho de G1 já foi decidido na janela da B), os 3 testes de GPU de relato de `cache_copia_gpu` (já rodaram na B).

## 4. Arquivos desta pasta

`CRITERIO.md`, `analisa-ab.py` (analisador, `autoteste`), `janela-ab.sh` (roteiro da janela), `lanca-ab.sh` (lançador a partir deste computador), `compila-ab.sh` (compila e roda os testes sem GPU no computador da 5090), `test-janela-ab.sh` (autoteste dos roteiros com ssh, nvidia-smi e binário falsos), `mutantes-ab.sh` (sabotagens do analisador, cada uma tem de reprovar o autoteste), `ab.env.exemplo`, `ab-local.env.exemplo`, `DUMP-AB.sha256` (os dumps do G-1, os mesmos de A e B), `CONGELADO.sha256` (tudo que a janela usa) e `CRITERIO-ANTES-DE-DADOS.sha256`. Rust novo: só `rust/moe-rt/tests/ab_integra.rs` (harness; 21 testes anunciados, 18 puros, 3 de GPU ignorados), que reaproveita `fechamento_g4e.rs` como módulo.

## 5. Como rodar (exec)

```
qual-runs/AB-JUNTAS-20261118/lanca-ab.sh --so-preflight   # copia, compila e confere SEM GPU (usa o ssh do computador da 5090)
qual-runs/AB-JUNTAS-20261118/lanca-ab.sh                  # preflight + janela dentro do janela-gpu-strata.sh (teto 900 s) + traz o resultado
python3 qual-runs/AB-JUNTAS-20261118/analisa-ab.py qual-runs/AB-JUNTAS-20261118/resultado-<carimbo>/ab
```

`lanca-ab.sh` lê o arquivo local `~/.config/lastro/ab-local.env` (modelo em `ab-local.env.exemplo`); se não existir, reaproveita `~/.config/lastro/b-local.env` da unidade B (as variáveis `B_*` valem como padrão das `AB_*`). `--dry-run` roda o envelope em simulação, mas COPIA e COMPILA no computador da 5090 como o modo normal.

## 6. O que não foi feito

NADA rodou em GPU, e nenhum comando tocou no computador da 5090 nem no Strata. O `lanca-ab.sh` foi exercitado só com `ssh` e `tar` falsos (`test-janela-ab.sh`).
