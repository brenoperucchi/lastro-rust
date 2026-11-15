# G4c: MoE na GPU (RTX 3080 Ti), relatório da janela

Janela de 15/11/2026, 03:29:40 a 03:29:51. Uma execução, `CRITERIO.md` (sha256 `30d3f9dc…f9ab`) congelado antes, roteiro `janela-g4c.sh`, teto de 300 s, GGUF lido antes para aquecer o page cache, voxtype parado e religado (`active` depois), ocupação vazia depois do stop, RTX 3080 Ti a 370 W. Log: `resultado-gpu-g4c-20261115.log`; medidas: `medidas-gpu-g4c-20261115.tsv`.

Resultado: `2 passed; 0 failed; 0 ignored`, `medidas: 33504; acima do limite: 0; tokens: 4188`, 0 trocas de conjunto de experts, 0 tokens com a marca CPU-dump, tempo 11 s, `VEREDITO: PASSA`. Critério: **APROVA** (40 camadas MoE em p1, p2 e p4; experts Q8_0 vindos do cache do G3b).

Maior razão medida/limite: contra o CPU, `shexp_gated` 0,329, `ffn_out` 0,211, `moe_out` 0,190, `probs` 0,171; contra o dump do llama.cpp, `shexp_gated` 0,620, `ffn_out` 0,597.

O que não cobre: velocidade fim a fim (11 s medem só este teste, sem sobreposição de cópia com cálculo), desempenho do cache em decode longo, o bloco GDN e a atenção juntos num forward completo (G4d), VRAM medida (G4e). Nenhum token trocou o conjunto de experts, então a regra do quase-empate não foi exercitada na GPU.

Decidido por delegação de 14/11, item 2 (janela na 3080 Ti com critério e roteiro congelados, execução única, sem repetição após REPROVA/SEM PROVA).
