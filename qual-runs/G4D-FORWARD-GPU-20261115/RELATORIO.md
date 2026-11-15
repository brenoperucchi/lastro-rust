# G4d1: janela da 3080 Ti, camada completa na GPU

Resultado: **PASSA**. Uma execução, 15/11/2026 04:31, critério `CRITERIO.md` (sha256 `0b100748…`) congelado antes da janela por `CONGELADO.sha256`.
Commit do código e do critério: fb161df. Revisão nível 2: 228 (rev-1 pediu mudanças, corrigidas) e 229 (APPROVE dos dois).

- Medidas: 25.644; acima do limite: 0; tokens: 4.280; trocas de conjunto de experts (CPU, GPU): 0.
- Maior razão contra o limite: 0,697 (`l_out` contra o dump do llama.cpp), 0,457 (`attn_residual` contra CPU), 0,439 (`l_out` contra CPU).
- Testes: `gpu_camada_` com 2 passaram, 0 falharam, 18,2 s (teto 300 s). Erros do cache e determinismo: ok.
- Voxtype parado pelo roteiro e religado, `active` ao fim.
- Log: `resultado-gpu-20261115-0431.log` (sha256 `7ba1fb94…`); tabela: `erros-medidos-20261115-0431.tsv` (sha256 `1d923080…`).

Ocorrência: o aviso de INÍCIO ao coordenador falhou (o `herdr-message` exige caminho absoluto para o corpo) e a janela rodou antes do reenvio. O início foi informado junto com o FIM.
Pendente com o Breno: push, KV 32/16, 5090/Strata.
