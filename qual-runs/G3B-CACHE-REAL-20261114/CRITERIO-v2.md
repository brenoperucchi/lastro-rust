# G3b: critério v2 da janela adicional de GPU (acerto), NÃO executada

Origem: revisão 211 (achado P2-a do rev-2). O critério original (`CRITERIO.md`, congelado e executado em 14/11/2026) exige na condição 2 produto sobre acerto, e o teste executado não mediu nenhum. Este arquivo NÃO altera o critério original; descreve só uma janela adicional que depende de aval do Breno.

Teste: `gpu_cache_acerto_bytes_e_produto` (`rust/moe-rt/tests/cache_experts.rs`), `--ignored --exact`, `LASTRO_GPU_TESTES=1`, Groot real, RTX 3080 Ti, uma execução, teto de 300 s, sem repetição automática depois de REPROVA ou SEM PROVA. Mesmas travas de janela do `CRITERIO.md`, com o roteiro corrigido `janela-g3b.sh` desta pasta (consultas validadas, ocupação conferida antes e depois do stop do voxtype, recibo no log).

APROVA só se: `1 passed; 0 failed; 0 ignored`, nenhuma linha `IGNORADO`; os 8 pedidos da segunda rodada são acertos (`hits == 8`), cada `addr` é igual ao do slot admitido na primeira rodada, `valida` verdadeiro, bytes lidos de volta da GPU idênticos ao arquivo (`read_at`) nos 8; produto Q8_0 do kernel G1g (gate, up e down de 3 experts desses acertos) dentro da regra do G1g sem alteração (|GPU - f64| <= gama(K/32+5+2)*soma|termos| + 1e-30*K; |GPU - CPU| <= soma desse limite com o da CPU, gama(K/64+8)); pinos, lotes abertos e pouso ocupado zerados no fim. Qualquer outra coisa: REPROVA. Nada é ajustado depois de ver dados.

Linha de comando exata (fixada no roteiro `janela-g3b.sh`, que a monta como array e aceita só o teto, inteiro de 1 a 300, padrão 300): `<binário de teste> gpu_cache_acerto_bytes_e_produto --exact --ignored --nocapture --test-threads=1`, com `timeout -k 10 <teto>`, `CUDA_VISIBLE_DEVICES=<UUID da 3080 Ti>`, `LASTRO_GPU_TESTES=1`, `LASTRO_EXIGE_MODELOS=1` e `GROOT_GGUF` passado explicitamente. Depois do stop do voxtype a lista de processos de computação da placa tem de estar vazia (qualquer PID recusa a janela).

Estado: escrito e compilado, nunca rodado na GPU. Antes de rodar: aval do Breno e sha256 deste arquivo, do teste e do roteiro em `CONGELADO.sha256`.
