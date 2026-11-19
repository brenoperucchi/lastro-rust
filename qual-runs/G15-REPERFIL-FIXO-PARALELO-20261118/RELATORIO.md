# G15: relatório (janela rodada em 19/11 03:32-03:39; resultado abaixo)

> **ATENCAO: a decisao abaixo (decode = C) saiu do analisador CORRIGIDO DEPOIS DE VER OS DADOS.** O analisador congelado (hash b1d871a1 do CONGELADO) deu SEM PROVA em tudo por um defeito de formato (a validade registra 6 chaves, ele comparava com 7). A correcao e de 3 linhas, sem mudar regra, limite nem constante; foi aceita pelo coordenador (19/11 03:44) sob condicoes: revisao nivel 1 do diff, mutante novo que pega o defeito (analisador-validade-compara-7-chaves, 171 mutantes no plano) e este aviso. Copia congelada: ~/.cache/lastro-rust/analisa-g15.py.congelado-b1d871a1.


## Janela e resultado (19/11)

Janela unica na 5090 pelo janela-gpu-strata.sh: INICIO 03:32:38, FIM 03:39:22 rc=0, GPU vazia confirmada antes de religar. Strata voltou: active, NRestarts=0, ActiveEnterTimestamp 03:39:22 (conferencia final de saude e do coordenador). Resultado em resultado-20261119-033200/ (validade: estado=VALIDA, 5 vereditos VALIDO, chaves efetivas fixo/paralelo/3/v2a/v2a/grade; controle ref/ref/3/v2a/v2a/grade). Saida completa do analisador: analise-decide-20261119.txt.

### Correcao do analisador depois dos dados (declarada)

O analisador congelado (hash b1d871a1 do CONGELADO, copia em ~/.cache/lastro-rust/analisa-g15.py.congelado-b1d871a1) deu SEM PROVA em tudo por um defeito de formato, nao por dado: a validade registra 6 chaves de ambiente (fixo/paralelo/3/v2a/v2a/grade) e o analisador comparava com 7 (incluia experts_grade_explicita, que so existe na tabela). O autoteste e os mutantes nao pegaram porque o gerador de validade falsa usava a mesma lista de 7. Correcao: comparar a validade com as 6 primeiras chaves (3 linhas; a tabela continua conferida com 8). Nao muda regra, limite nem constante. Autoteste ok; novo hash do analisa-g15.py 8b7a55b8...; mutantes analisador-* reexecutados no Debian com o analisador corrigido (19/11 03:41): 77 de 77 detectados (e o mutante novo analisador-validade-compara-7-chaves, que reverte exatamente a correcao, e detectado: 5 de 5 no filtro analisador-validade-*); como o gerador de validade falsa agora usa o formato real (6 chaves), o autoteste passa a reprovar o defeito de 7 chaves; a correcao vai a revisao nivel 1. Por ter sido feita com os dados ja vistos, o coordenador pode exigir a releitura do diff antes de aceitar a decisao.

### Numeros (principal fixo+paralelo, parede)

- Decode: p2 14,66 ms/token, p4 14,86 ms/token (R1 0,998 e 1,003; R2 3,8%); G14 antiga (ref/ref) 18,70 ms: 1,275x, igual ao AB-JUNTAS (1,286x). Controle ref/ref reproduz a G14 (diferenca 0,1% e 1,1%).
- Decode, frentes (fracao do passo; teto teorico): C execucao de kernels 45,6% a 60,7% (1,84x a 2,55x); L lancar/esperar kernels 13,1% a 28,3% (1,15x a 1,39x); O aloca/sobe/baixa/sync 18,9% (1,23x); R CPU 3,2% e B copia de experts 0,2% (ambas abaixo do piso de 13%).
- **DECISAO (decode, p2 e p4 juntos): C** (C >= 1,5x de cada outra acima do piso). p3 no decode tambem C.
- Decode: 972 kernels, 182 subidas, 253 baixadas e 40 syncs por token (1.447 operacoes de GPU). Maiores alvos dentro de C (ms/token): experts.kernel 2,65, gdn_proj.kernel 2,38, shared.kernel 1,88, gdn_nucleo 1,00.
- Prefill (so relato): p2 e p4 SEM ORDEM (B e C dentro de 1,5x); p3 B. No p2 prefill_resto a copia de experts e 44,9% do passo (11,83 ms de 26,33).
- Fora do kernel no decode: 54,4% do passo (39,3% com G2 bruto).

### Proposta da unidade seguinte (volta ao coordenador antes de virar codigo)

1. Decode: o proximo gargalo e a execucao dos kernels (C), com os lancamentos (L, O) logo atras. Primeira unidade: atacar os tres kernels mais pesados (experts, gdn_proj, shared; juntos 6,9 de 10,8 ms de kernel por token) com microbench isolado no padrao G13, e em paralelo medir quanto dos 972 lancamentos/token cabe num grafo CUDA ou fusao (frente L+O, ate 1,15x a 1,39x). Decidir entre as duas por medida, nao por palpite.
2. Predicao de experts (ideia acima): no decode a copia de experts e 0,2% do passo, entao o preditor nao ajuda o decode neste padrao. So tem espaco no prefill (p3 e p2/p4 quase empatados), onde a copia e ate 44,9%. Vale so como unidade de prefill, depois de medir a taxa de acerto em CPU.
3. Pendencias da G15: revisao nivel 1 do oraculo do mutante (em andamento) e da correcao do analisador; push so com aval.

## Prova por mutantes (resultado final)

- 1a rodada completa (19/11 01:02, Debian, 4 jobs): 147 de 170; 23 nao detectados (17 com texto esperado errado, 6 lacunas reais de teste).
- Apos o reforco dos testes (19/11 02:59, Debian, 4 jobs, TasksMax=300): **170 de 170 detectados** em 74 min 42 s; cada mutante conferido por .rc e por linha ok. Hash do CONGELADO usado: b1d871a1... (revisado na rodada 285).
- Rodada 285 (rev-2 APPROVE, rev-1 sem parecer): P3 aceito. O oraculo do mutante pacote-sem-fixture-nao-compila aceitava qualquer falha de compilacao; a saida real mostrou que a compilacao do mutante caia por moe-monitor ausente na copia, nao pela fixture. Oraculo trocado para a conferencia de dependencias ("FALHA dependencias: ... a2_sim_passo_barreira.json fora do manifesto"), sem compilacao; mutante reexecutado sozinho no Debian (19/11 03:30): 1 de 1 detectado. mutantes-g15.sh e CONGELADO refeitos depois do APPROVE; os outros 169 mutantes nao foram alterados (ultima lista completa: 170 de 170 com o hash b1d871a1... do CONGELADO).
- Rodada 285 fechou so com o rev-2: o rev-1 (Codex reciclado) ficou sem parecer utilizavel, como na 280; por decisao do coordenador (18/11) a unidade fecha so com o rev-2 e o rev-1 nao e reidratado. A troca do oraculo do mutante pacote-sem-fixture, feita depois do APPROVE, vai a revisao nivel 1 (pedido do coordenador, 19/11) antes de o commit 9e334c8 ser tratado como fechado.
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
