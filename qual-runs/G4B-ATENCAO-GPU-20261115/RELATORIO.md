# G4b: atenção do Qwen3.5 na GPU (RTX 3080 Ti), relatório da janela

Janela de 15/11/2026, 02:18:16 a 02:18:20. Uma execução, `CRITERIO.md` (sha256 `c323c1fa…1806`) congelado antes, roteiro `janela-g4b.sh`, teto de 300 s, voxtype parado e religado (`active` depois), ocupação vazia depois do stop, RTX 3080 Ti a 370 W. Log: `resultado-gpu-g4b-20261115.log`; medidas: `medidas-gpu-g4b-20261115.tsv`.

Resultado: `2 passed; 0 failed; 0 ignored`, `medidas: 10908; acima do limite: 0`, `VEREDITO: PASSA`. Critério: **APROVA** (10 camadas de atenção em p1, p2 e p4, KV F32 por camada na VRAM).

Maior razão medida/limite: contra o CPU, `attn_out` 0,232, `attn_res` 0,199, `att` 0,196, `att_porta` 0,191, `k_norm` e `k_rope` 0,141, `q_norm` 0,083, `q_rope` 0,084, `k_cache` 0,066, `v_cache` 0,000; contra o dump do llama.cpp, `attn_res` 0,682 e `attn_out` 0,679.

O que não cobre: velocidade, projeções (q, k, v entram prontos do CPU e `wo` roda em CPU), KV em F16 (só contas de bytes), atenção com mais de uma fatia de 64 posições nos casos reais (só no sintético de diagnóstico, sem limite), MoE. Próxima etapa: G4c (MoE com o cache do G3b e o kernel Q8_0), conforme o plano do G4.

Decidido por delegação de 14/11, item 2 (janela na 3080 Ti com critério e roteiro congelados, execução única, sem repetição após REPROVA/SEM PROVA).
