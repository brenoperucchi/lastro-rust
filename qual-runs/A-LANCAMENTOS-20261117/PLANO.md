# A: plano da unidade de lançamentos por token (preparação sem GPU)

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. A G14 decidiu A: decode 18,75 ms por passo; o custo por token em lançamentos, alocações, subidas, descidas e esperas é o que sobra depois dos kernels da G12 e G13. Esta etapa NÃO usou GPU.

## 1. Alterações concretas (todas atrás de `LASTRO_RASCUNHO=fixo`; padrão `ref`)

1. Descida direta: `cuda_core::memcpy_dtoh_async` para o Vec do host mais `synchronize` (precedente em `src/cache/core.rs`), no lugar de `zeros` temporário + `memcpy_dtod_async` + `copy_device_to_host_vec`. Elimina 1 alocação por descida (nas 5 por camada de atenção/MoE, as G por expert e as de logits).
2. Subida no lugar: `memcpy_htod_async` no tensor existente (x, qfull, k_in, v_in, tab e lens da atenção, entrada da camada, x do modelo), sem criar tensor.
3. `bloco` não repete a subida de x quando vem de `passo` (que já subiu).
4. As 3 descidas do moe_soma viram 3 cópias e 1 espera (`baixa_varias`).
5. Tabela de 192 B (24 i64) do agrupamento dos experts: buffer fixo `tab_d` com espelho `tab_h`, enfileirada sem espera própria (o primeiro kernel que sincroniza a cobre).
6. `acc_a` não é zerado no caminho grade (`moe_acc_grade` escreve todo o `out`).

## 2. Chave

`LASTRO_RASCUNHO` = `ref` (padrão, e sem a variável) ou `fixo`; qualquer outro valor é erro. Lida do ambiente uma vez; `define_chave` existe só para o harness alternar as duas vias no mesmo processo. O ESCOPO do padrão (motor inteiro, só o Lastro, servidor) NÃO foi decidido: é decisão do Breno depois do relatório.

## 3. Risco

- Corretude: só muda movimentação de dados; esperado bit a bit igual. Risco principal: subida no lugar sobre um tensor ainda em uso pela stream, e a tabela enfileirada sem espera (o Vec do host tem de viver até a próxima espera). Mitigação: `unsafe enfileira_em` com o espelho no struct (vive tanto quanto o buffer), testes de GPU `#[ignore]` e comparação cruzada C2/C3 em 4 prompts.
- Desempenho: as cópias diretas podem não ganhar se o custo dominante for a espera, não a alocação. A prova de efeito (CRITERIO 2) separa "o mecanismo não agiu" de "agiu e não ganhou".
- VRAM: +192 B.

## 4. Contagens esperadas por token de decode (Groot: 40 camadas, 8 experts)

`ref` 1.979 operações (ver `contagem_decode`), `fixo` 1.447 (alocação 0). Kernels iguais (a unidade não troca nenhum). Fórmulas e testes em `rust/moe-rt/src/rascunho_fixo.rs`.

## 5. Meta mínima realista

G3o: 6,1 ms por passo de lançamento total. Estimativa da economia: 2 a 4 ms (de 18,75). Meta congelada: ganho agregado >= 1,08 (cerca de 1,5 ms) e >= 1,04 em cada prompt pequeno; 1,15 (cerca de 2,4 ms) só relato.

## 6. O que não foi feito

NADA rodou em GPU; o cubin no `tileiras` só roda onde o `tileiras` existe (`compila-a.sh`); a janela falsa usa binários falsos.

CRITERIO.md corrigido antes dos dados (nenhuma janela rodou): só o teto da janela passou de 600 s para 720 s (envelope com --teto 780, como na G13), pelo achado 2 do parecer lastro-rust-271 (rev-2); o analisador também passou a comparar os kernels por token antes do caminho (achado 1), conforme a ordem já escrita no CRITERIO §3.
