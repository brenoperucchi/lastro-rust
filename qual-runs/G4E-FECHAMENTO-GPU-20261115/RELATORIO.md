# G4e: janelas da 3080 Ti, fechamento da fase A

Resultado: **PASSA** nos dois perfis. Uma execução por perfil, 15/11/2026: base às 06:06:09 (23 s) e p3 às 06:06:41 (152 s). Critério `CRITERIO.md` (sha256 `9b001b97…`) escrito antes dos dados e congelado por `CONGELADO.sha256`.
Commit do código e do critério: 6a2a13e. Revisão nível 2: 232 (rev-2 pediu mudanças: V2 virou relato, teto do p3 em 600 s, decisão A no critério, relatos de prefill) e 233 (APPROVE x2).
Decisão do p3: opção A (janela própria, teto 600 s), por delegação de 14/11, itens 1 e 2, registrada no critério antes dos dados.

## Perfil base (p2, 53 tokens)
- Granite (`motor_gpu`, 31 fixtures): passou (rc=0, teto próprio de 60 s).
- Logits contra o dump nos 5 passos: L2 entre 2,7e-2 e 7,6e-2 (limite 1,528e-1); `logit_abs` até 1,166 (limite 2,333); argmax igual ao dump nos 5 passos.
- VRAM: sobrecusto real 288.306.688 B (dentro da folga declarada de 1 GiB mais o workspace); V2 só relato, `aux_do_modelo` 17.905.152 B.
- Velocidade (só medida): prefill 6,69 tok/s total (primeiro token 4,6 s a frio; tokens 2 a 53: 15,75 tok/s); decode 18,88 tok/s (mediana 48,6 ms/passo).

## Perfil p3 (2.217 tokens)
- Logits contra o dump dentro do limite D; prova de correção só pelo L2 e `logit_abs` (argmax só relato, como declarado).
- VRAM: pico 11.858.280.448 B de 12.746.948.608 B; sobrecusto real 288.306.688 B.
- Velocidade (só medida): prefill 14,93 tok/s total (2.217 tokens em 148,5 s; primeiro token 4,7 s a frio; tokens 2 a 2.217: 15,41 tok/s); decode 14,34 tok/s (4 passos, mediana 67,3 ms).
- Sem referência do llama.cpp em GPU para o Groot no repo; razão fica para medição própria, com janela e critério dela.

Voxtype parado pelo roteiro e religado, `active` ao fim, nas duas janelas. Os logs não contêm o UUID da placa.
Pendências: KV F16 e prefill em lote (G4f, kernel novo); decisões do Breno: push, KV 32/16, 5090/Strata, medição do llama.cpp em GPU do Groot.
