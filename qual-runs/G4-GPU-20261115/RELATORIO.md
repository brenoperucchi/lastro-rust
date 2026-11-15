# G4a: GDN e convolução causal F32 na GPU (RTX 3080 Ti), relatório da janela

Janela de 15/11/2026, 01:11:59 a 01:12:04. Uma execução, critério `CRITERIO.md` (sha256 `a7cd0927…d23`) congelado antes, roteiro `janela-g4a.sh`, teto de 300 s, voxtype parado e religado (`active` depois), ocupação vazia depois do stop, placa RTX 3080 Ti a 370 W. Log: `resultado-gpu-g4a-20261115.log`; medidas: `medidas-gpu-g4a-20261115.tsv`.

Resultado: `2 passed; 0 failed; 0 ignored`, `medidas: 24270; acima do limite: 0`, `VEREDITO: PASSA`. Critério: **APROVA** (30 camadas GDN em p1, p2 e p4, com o estado próprio da GPU).

Maior razão medida/limite: contra o CPU, `gdn_out` 0,344, `ssm` 0,378, `gate` 0,221, `lin_out` 0,188, `bsig` e `conv_silu` 0,063, `conv` 0,000; contra o dump do llama.cpp, `gdn_out` 0,806, `lin_out` 0,565, `ssm` 0,549, `conv` 0,526. O teste sintético ficou em L2 relativo de 4e-8 a 1,7e-7 contra o oráculo f64.

O que não cobre: velocidade, o kernel Q8_0 (entra na G4c), `ssm_out` (roda em CPU sobre o `gn` da GPU), atenção e MoE. Próxima etapa: G4b (atenção do Qwen3.5 com KV F32 parametrizável), conforme `PLANO-ETAPAS.md`.

Decidido por delegação de 14/11, item 2 (janela na 3080 Ti com critério e roteiro congelados, execução única, sem repetição após REPROVA/SEM PROVA).
