# G15: relatório (preparação; a janela NÃO rodou)

Estado: nenhuma medição em GPU foi feita. Este arquivo só registra a preparação. Depois da janela, o relatório traz as tabelas, R1 e R2, as contagens por token, a fração fora do kernel, as cinco frentes e seus tetos, a linha `DECISAO (decode, p2 e p4 juntos)`, o controle (p2 e p4) e a proposta da unidade seguinte, que volta ao coordenador antes de virar código.

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Conjunto congelado: `CONGELADO.sha256`.
Resultado sem dados: SEM PROVA.

## Prova por mutantes (resultado final)

- 1a rodada completa (19/11 01:02, Debian, 4 jobs): 147 de 170; 23 nao detectados (17 com texto esperado errado, 6 lacunas reais de teste).
- Apos o reforco dos testes (19/11 02:59, Debian, 4 jobs, TasksMax=300): **170 de 170 detectados** em 74 min 42 s; cada mutante conferido por .rc e por linha ok. Hash do CONGELADO usado: b1d871a1... (revisado na rodada 285).
- Rodada 285 (rev-2 APPROVE, rev-1 sem parecer): P3 aceito. O oraculo do mutante pacote-sem-fixture-nao-compila aceitava qualquer falha de compilacao; a saida real mostrou que a compilacao do mutante caia por moe-monitor ausente na copia, nao pela fixture. Oraculo trocado para a conferencia de dependencias ("FALHA dependencias: ... a2_sim_passo_barreira.json fora do manifesto"), sem compilacao; mutante reexecutado sozinho no Debian (19/11 03:30): 1 de 1 detectado. mutantes-g15.sh e CONGELADO refeitos depois do APPROVE; os outros 169 mutantes nao foram alterados (ultima lista completa: 170 de 170 com o hash b1d871a1... do CONGELADO).
- Defeito anterior (64 mutantes dentro de sub(), recursao) corrigido em 18/11.

## Pergunta aberta para a unidade seguinte: predicao de experts

Origem: ideia do Breno (19/11), vista em algum runtime/projeto nao identificado; sem fonte verificada. Hipotese: prever quais experts a proxima camada (ou o proximo token) vai pedir e copia-los enquanto a GPU calcula, escondendo a latencia da copia pelo PCIe.

- O que seria: um preditor pequeno (camada linear ou MLP minuscula sobre o estado interno da camada atual) e/ou heuristica de reuso (LRU, frequencia). Nao e uma LLM externa: uma chamada de API (centenas de ms) nao cabe numa decisao por camada (dezenas de ms por token inteiro).
- Onde pode ajudar: decode, quando os experts nao cabem na VRAM e a espera da copia domina. No prefill quase todos os experts sao tocados, ganho pequeno. Com todos os experts na VRAM, ganho proximo de zero.
- Relacao com o que existe: o cache de experts e a copia paralela (padrao atual) ja atacam o mesmo problema de forma reativa.
- Como o G15 decide: se a fracao do decode gasta esperando copia de experts (frente de cache/copia na tabela do G15) for o proximo gargalo, o preditor vira candidato; se for outro (kernel, lancamentos, CPU), nao.
- Primeira medida proposta (so CPU, sem GPU, sem janela): registrar o roteamento real por camada/token de um trecho de decode e medir a taxa de acerto de (a) reuso do token anterior e (b) um preditor linear simples sobre o estado da camada anterior. Sem taxa de acerto alta, nao vale implementar a copia antecipada.
- Referencias a conferir antes de citar (nomes de memoria, nao verificados): Pre-gated MoE, MoE-Infinity, HOBBIT, ProMoE, AdapMoE.
- Decisao: so vira codigo com aval do coordenador depois do relatorio do G15.
