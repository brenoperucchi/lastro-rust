# G3b: critério da janela de GPU (congelado antes de rodar na GPU)

Teste: `rust/moe-rt/tests/cache_experts.rs`, os 3 testes `gpu_*` (`--ignored`, `--test-threads=1`), Groot-19B-A3B Q8_0 real, RTX 3080 Ti, `LASTRO_GPU_TESTES=1`, uma execução só, teto de 1200 s, sem repetição automática depois de REPROVA ou SEM PROVA.

Veredito APROVA só se TODAS as condições valerem:
1. `test result: ok. 3 passed; 0 failed; 0 ignored` e nenhuma linha `IGNORADO` na saída (qualquer `IGNORADO` = SEM PROVA).
2. `gpu_cache_bytes_produto_despejo_e_simulador`: bytes de cada slot e de cada área de pouso lidos de volta da GPU idênticos, bit a bit, aos lidos do arquivo por `read_at`; contagens exatas (24+40 faltas, 16 bypass, 0 despejos no prefill cheio; 8 acertos; 8 despejos no decode com os 8 mais antigos fora de uso saindo); entradas de experts despejados falham em `valida`; eventos iguais aos do simulador G3a (`SemDespejoNoPrefill`, `PorClasse`) para a mesma sequência de pedidos; pinos, lotes abertos e pouso ocupado zerados no fim; staging pinned constante em 16 MiB; produto Q8_0 do kernel G1g (gate, up e down de 8 experts, incluindo acerto, falta, bypass e slot reaproveitado) dentro da regra do G1g, sem alteração: |GPU - f64| <= gama(K/32+5+2)*soma|termos| + 1e-30*K e |GPU - CPU| <= soma desse limite com o da CPU (gama(K/64+8)).
3. `gpu_cache_expert_em_uso_protegido`: com o pool inteiro em uso, 0 despejos e 4 bypass; os bytes dos itens em uso continuam idênticos ao arquivo; depois de `liberar`, o mesmo pedido despeja 4 e os bytes novos batem; pinos zerados.
4. `gpu_cache_orcamento_respeitado_e_falha_limpa`: `bytes_vram` = 110 slots exatos; VRAM perdida pelo device em [bytes_vram, bytes_vram + 64 MiB]; VRAM devolvida ao cair (dentro de 64 MiB); orçamento menor que um expert => `NaoCabe`; orçamento de 14 GiB => `Dispositivo` (alocação recusada) sem VRAM presa (dentro de 64 MiB).

REPROVA: qualquer asserção falhar ou o teste passar do teto de 1200 s. Os valores acima não são ajustados depois de ver dados.

Travas da janela: potência 370 W conferida, nenhum outro processo de computação na 3080 Ti (só o voxtype, que é parado e religado), UUID fixo em `CUDA_VISIBLE_DEVICES`, nunca a 5090, nunca parar o Strata.
