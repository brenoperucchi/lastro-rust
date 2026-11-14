# Calibração (i) CPU x CUDA parcial (14/11/2026)

Estado atual: a janela v1 rodou (14/11, 18:54) e deu **REPROVA**; o critério **v2** está congelado e a nova janela (UMA, com aval) ainda NÃO rodou. O que vem depois da seção v2 é o texto da preparação original (v1); as frases "nada rodou em GPU" e "nenhuma execução" valem só para essa preparação. Nenhum número de ruído é oficial até o v2 aprovar.

## Janela real de 14/11 (v1)
- **Resultado:** REPROVA, código 3, 27 s, voxtype parado e religado (`erro_voxtype=0`), placa 3080 Ti, 370,00 W. C0 (`-ngl 0`) passou o portão bit a bit (digest igual); C1, C2 e C3 rodaram (5 s cada, pico de GPU ~11,1 GiB); a análise veio depois e acusou `CPU-NAO-IDENTICO` em `s0-l_out-25` (ngl16-p1, ngl16-p1-rep, ngl16-p2) e em s2 e s4 do p2: máximo absoluto 1,1920929e-07 (grandeza que não é a distância em ulps por elemento; ver `criterio-v2.txt`, item 2). Sem NaN/Inf; C3 idêntico a C1 (4.931 arquivos). Extrato do log e do resultado, sem caminhos locais: `v1/` (e `resultado-20261114/`, saída do analisador v1).
- **Regra aplicada:** critério v1, seção 7: REPROVA, sem ajuste de limite, sem repetição. Os números das camadas 26 a 39 e dos logits (l2_rel até ~0,053, logits até ~0,62) são **informativos** e não fixam `k`, `atol` nem `k₂`.
- **Não conformidade registrada (revisão 206):** o v1 prometia encerrar na primeira falha, mas só analisava depois de rodar C1, C2 e C3; o v2 verifica depois de cada dump.
- **Causa provável (HIPÓTESE, não confirmada):** o scheduler do ggml põe no CUDA as operações sem peso do fim da camada 25 (sigmoid, mul e add do shared expert) porque o consumidor, a camada 26, está na GPU. Evidência: primeiro tensor diferente `ffn_shexp_gated-25`, entradas idênticas byte a byte, sem peso nessas operações. A D1 (abaixo) confirma ou não.

## Critério v2 (congelado em `criterio-v2.txt`, sha em `CRITERIO-v2.sha256`)
- **Única mudança de regra:** a camada de fronteira B = K−1 (K = primeira camada na GPU = 42 − ngl; B = 25 em `-ngl 16`, 31 em `-ngl 10`) vira zona de transição. As camadas 0..B−1 (0..24) continuam exigindo diferença zero; a camada B tem limite fixo, `rel_ref <= 1e-6` e `l2_rel_token_max <= 1e-6` em `l_out`, top-8 igual e erro relativo dos pesos `<= 1e-6` no roteamento, sem NaN/Inf. O ruído oficial continua sendo as camadas **>= K (>= 26)** mais os logits; a camada 25 é relatada à parte e fora do oficial. O 1e-6 é uma **tolerância de engenharia** congelada antes da coleta v2, não derivada da aritmética nem escolhida a partir do resultado da janela v2; cancelamento nas somas pode amplificar o erro relativo (contraexemplo no `criterio-v2.txt`, item 3c). Os dados v1 (rel_ref até 4,5e-8) a tornam folgada, mas não a originaram.
- **D1** (informativa, mesma janela, depois de C0..C3 aprovadas): `g1-dump` p1 `-ngl 16` com `GGML_SCHED_DEBUG=2` e `-v` (variável lida em `ggml-backend.cpp:1962`, impressão em `:1145`, filtro de verbosidade em `common/log.cpp:96`), stderr em `d1-ngl16-p1.err`, extrato em `d1-extrato.tsv` e `d1-resumo.txt` (camadas 25 e 26). Falha ou timeout não anula C0..C3. **Extrato por tensor: a preencher depois da janela (ainda não rodou).**
- **Verificação imediata:** cobertura, digest, contexto, finitude, camadas 0..B−1 e limite da fronteira depois de cada dump, antes da configuração seguinte; a primeira falha bloqueia o resto e religa o voxtype; a análise agregada vem depois de religar.
- **Correções do roteiro (revisão 206):** ocupação da GPU validada (status e formato) em toda consulta, falha = desconhecida = nada é lançado e o voxtype é religado; tetos só inteiros positivos até 420 e 1200 s, recusados antes de qualquer stop; log da janela com `nvidia-smi --query-gpu=name,uuid,power.limit,memory.used` antes da primeira execução e lista de processos depois de cada execução.
- **Arquivos v2:** `criterio-v2.txt`, `CRITERIO-v2.sha256`, `roda-calibracao-janela-v2.sh`, `analisa-calibracao-v2.py`, `extrai-d1-sched.py`, `test-analisa-calibracao-v2.py`, `test-extrai-d1-sched.py`, `test-roteiro-janela-v2.sh`. Os arquivos v1 (`criterio.txt`, `CRITERIO.sha256`, `roda-calibracao-janela.sh`, `analisa-calibracao.py`, os testes v1) ficam intocados como histórico (o `sha256sum -c CRITERIO.sha256` do v1 continua dando OK).
- **Comandos (janela v2, só o exec, com aval; `env-exemplo.sh` preenchido, pasta de logs nova):**
```
./roda-calibracao-janela-v2.sh --seco [--com-extra]                 # confere tudo, nada é parado
G1CAL_AUTORIZADO=1 ./roda-calibracao-janela-v2.sh      # janela real (a oficial roda SEM --com-extra): UMA, sem repetição sem novo aval
python3 -W ignore -I -B test-analisa-calibracao-v2.py "$G1_SAIDA/g1-p1"
python3 -W ignore -I -B test-extrai-d1-sched.py
./test-roteiro-janela-v2.sh
```
- **O que o v2 prova e o que não prova:** a configuração é determinística e a mesma da v1, então C1, C2 e C3 do v2 devem reproduzir os da v1 **bit a bit**. Aplicado aos dumps v1, o analisador v2 já dá COMPLETO (fronteira: rel_ref máx. 4,5e-8). Sem `--com-extra`, o COMPLETO do v2 é essencialmente uma remedição do v1 sob a regra nova, e **não** uma confirmação independente da regra da fronteira. O v2 traz: a D1, a conduta corrigida (verificação imediata, ocupação validada, tetos validados) e a confirmação do determinismo em outra sessão. O relatório final compara os digests de C1..C3 do v2 com os do v1.
- **Decisão do exec:** a janela oficial roda **sem `--com-extra`** (um REPROVA do extra derrubaria o resultado oficial por uma configuração que o Breno não aprovou).
- **D1 e travas:** a D1 não tem exceção às travas de ocupação (antes ou depois dela, consulta desconhecida = SEM PROVA, processo estranho = REPROVA); só o rc do dumper dela, o timeout e a falta de debug, isoladamente, não anulam C0..C3. O extrator lê os nós por posição (de `ffn_shexp-B` a `ffn_out-B`), porque os nomes saem truncados em 20 caracteres (a sigmoid vira `shared_expert_gate_s`).
- **Também no roteiro:** `G1CAL_TESTE=1` exige os três falsos; `--seco` não cria pasta nem lock; código 2 depois do stop religa o voxtype e grava um `RESULTADO-janela.txt` curto.
- **Ainda hipótese:** a causa da diferença na camada 25 (scheduler), até a D1; e a folga de memória do `-ub 4096` (pico real no v1: ~11,1 GiB de 12 GiB, ~1,2 GB de folga).

---
# Preparação original (v1), 14/11/2026: texto histórico


[Vale só para a PREPARAÇÃO, antes da janela v1.] Nada rodou em GPU nem executou binário CUDA. Compilar usou só CPU (`CUDA_VISIBLE_DEVICES` vazio); a única conversa com a placa foram consultas de leitura do `nvidia-smi` (modo `--seco`). Sem Strata, ssh ou 5090. Caminhos locais ficam em variáveis (`env-exemplo.sh`).

## O que está pronto
- **Build CUDA** do commit `0893ec98…` em pasta própria (fora do repo, fora do build CPU e do `build/` da árvore do llama.cpp, que não foram tocados): `build-referencia-cuda.sh`. Arch 86 só, nvcc 13.4, GCC 16.2.1 igual ao da referência (e compilador de host do nvcc, sem `-allow-unsupported-compiler`). O script lê o `CMakeCache.txt` do build CPU, usa o mesmo compilador e recusa se `NATIVE/LLAMAFILE/REPACK` não forem ON, se houver flags extras ou se a saída for uma das pastas protegidas. Compilou (`make rc=0`). Flags de compilação do `ggml-cpu` idênticas às do build CPU e `libggml-base` com o mesmo sha256; `libggml-cpu` tem sha256 diferente (mesmas flags e fonte), então quem prova a equivalência é o portão `-ngl 0` bit a bit. Identidade e hashes: `identidade-referencia-cuda.txt`, `BINARIOS-CUDA.sha256`.
- **g1-dump contra o build CUDA:** `build-dump-cuda.sh` (só compila). **Mudança no dumper (`G1-REFERENCIA-20261114/dump/g1-dump.cpp`):** só uma opção nova e opcional, `--g1-forca ids.txt` (sequência forçada: o token de entrada do passo k+1 passa a ser o argmax do passo k do `ids.txt` dado, em vez do argmax local; o `ids.txt` gravado continua com o argmax local; recusa arquivo ausente ou com poucos passos, código 2). Sem a opção, o comportamento é o antigo. `-ngl`, `--no-op-offload`, `--no-host` e `-fit` já eram aceitos pelo parser do llama.cpp, então não precisei de variável de ambiente. Prova de retrocompatibilidade (CPU, build de referência, `-ngl 0`): o dumper novo, sem a opção e com `--g1-forca` apontando para o `ids.txt` do G-1, reproduz o digest do p1 (`4be6cb72…24b6`). Por que a opção: no p1 a margem do passo 0 é 0,042; sem forçar, qualquer diferença de argmax faria os passos seguintes terem contextos diferentes e inúteis. O `g1-dump` do build CPU não foi recompilado (o `g1-dump.cpp` mudou, então o sha da fonte em `identidade-referencia.txt` do G-1 já não é o de agora).
- **`criterio.txt` + `CRITERIO.sha256`** (congelado antes dos dados; o roteiro confere o sha de critério, roteiro, analisador, dumper, digests da referência, prompts, lista de binários).
- **`roda-calibracao-janela.sh`**: uma janela, travas pedidas (UUID, 370 W, só voxtype na GPU, memória de GPU <= 1500 MiB com o voxtype parado, voxtype parado e confirmado inactive antes de CUDA, trap que religa e confirma active, noclobber, `timeout -k 10` por execução, teto de 1200 s da janela, flock de janela única, códigos 0/2/3/4 e 5 se o voxtype não religar, pmon e nvidia-smi só informativos, aprovação por `G1CAL_AUTORIZADO=1`, nunca repete sozinho e recusa reaproveitar a pasta de logs). `--seco` faz todas as conferências e imprime o plano sem parar o voxtype nem rodar CUDA.
- **`analisa-calibracao.py`**: ruído por camada e global, logits, roteamento (com quase-empate), determinismo; `RESULTADO.md` e `resultado.tsv`.
- **Testes:** `test-analisa-calibracao.py` (16 casos sintéticos, incluindo ruído zero, ruído conhecido, NaN, Inf, tipo trocado, tamanho errado, arquivo ausente, contexto diferente, camada de CPU diferente, portão, roteamento, determinismo) e `test-roteiro-janela.sh` (58 verificações com nvidia-smi, systemctl e g1-dump falsos, sem GPU e sem tocar no voxtype real).

## -ngl escolhido: 16 (conta)
No llama.cpp (`src/llama-model.cpp:1690`) as posições são 0..41 (41 = camada de saída, 40 = camada MTP sem tensores carregados) e `-ngl N` põe na GPU as **últimas** N posições. Não são as camadas 0..N-1. `token_embd` fica sempre na CPU. Logo `-ngl 16` = saída + blocos 26..39 (14 blocos; atenção em 27, 31, 35, 39).

Pelo manifesto: blocos 26..39 + `output.weight` (540.344.320 B) + `output_norm` (8.192 B) = **7.070.588.416 B = 6.743 MiB (6,59 GiB)**. Orçamento: 12.288 MiB; contexto CUDA ~400 MiB; KV de 4 camadas de atenção a 4096 em F16 = 32 MiB; estado GDN e conv < 100 MiB; buffer de cálculo para `-ub 4096` estimado em até ~3 GiB (pior caso, não medido). Soma ~10,3 GiB, folga ~1,7 GiB. `-ngl 18` deixaria ~1,1 GiB (7.637 MiB de pesos); `-ngl 99` não cabe (17,4 GiB de blocos). Extra opcional (`--com-extra`): `-ngl 10` = blocos 32..39 + saída = 4.076 MiB. Mantive `-c 4096 -b 4096 -ub 4096` (os da referência) para o portão bit a bit; é o que torna o buffer de cálculo o maior risco de memória.

## Comandos exatos (a partir desta pasta; `env-exemplo.sh` preenchido)
```
./build-referencia-cuda.sh && ./build-dump-cuda.sh        # já feitos nesta máquina
python3 -W ignore -I -B test-analisa-calibracao.py "$G1_SAIDA/g1-p1"
./test-roteiro-janela.sh
./roda-calibracao-janela.sh --seco [--com-extra]           # confere tudo, nada é parado
G1CAL_AUTORIZADO=1 ./roda-calibracao-janela.sh [--com-extra]   # janela real (só o exec, com aval)
```
Logs em `$G1CAL_LOGS` (pasta nova e vazia por janela), dumps em `$G1CAL_SAIDA/g1cal-<config>`, análise em `$G1CAL_LOGS/analise/RESULTADO.md`.

## Tempo estimado (pelo tamanho; não medido em GPU)
O dump em CPU do p1 levou ~3 s e o do p2 ~5 s (modelo no cache de páginas). Em CUDA somam-se inicialização do contexto, cópia de ~6,7 GiB para a VRAM e a sincronização por nó que o callback do dumper impõe: estimo 30 a 90 s por execução (p2 perto do teto da faixa), 3 a 6 min para as 4 obrigatórias, bem abaixo do teto de 1200 s. Se o cache de páginas estiver frio, some a leitura de 20 GB do SSD.

## Riscos
- **Memória da GPU:** o buffer de cálculo do `-ub 4096` não foi medido; se o llama.cpp não alocar, a execução cai em SEM PROVA (e a janela encerra). O pico de memória sai de `nvidia-smi` em cada `<config>.nvidia-smi.csv`.
- **Portão `-ngl 0`:** pode falhar por motivo que não é de CPU diferente (ex.: com a GPU presente o grafo é particionado pelo scheduler, ou a ordem de fusão de operações muda). Por isso `--no-host` e `-fit off` são fixos; se mesmo assim falhar, é REPROVA e a calibração para ali.
- **Offload de operações:** `--no-op-offload` fixo e registrado; sem ele o prefill do p2 (53 tokens) levaria operações de camadas de CPU para a GPU. O callback do dumper (`cb_eval`) desliga fusões e CUDA graphs no grafo medido: o ruído medido é o desse modo, não o do llama.cpp em produção.
- **nvcc:** 13.4 com GCC 16.2.1 compilou sem flag de compilador não suportado; um upgrade de qualquer um dos dois invalida o build (hashes conferidos pelo roteiro).
- **CPU-NAO-IDENTICO** (camada de CPU diferente da referência em -ngl 16) reprova de propósito: se acontecer, o ruído não é do backend.
- O analisador usa a margem 2 x erro dos logits e 2 x erro dos pesos como regras de quase-empate (definidas no critério, não ajustáveis depois).

## O que NÃO foi feito (na preparação; a janela v1 depois rodou e deu REPROVA, ver acima)
- Nenhuma execução em GPU nem de binário CUDA (inclusive `--help`); nenhum número de ruído(i) real; o tempo por execução em CUDA e o buffer de cálculo são estimativas.
- Parcela (ii), perplexidade de referência e p3 (reservado).
- `k`, `atol` e `k₂` do G2 (a calibração só entrega os números).
- O `identidade-referencia.txt` do G-1 não foi editado (a mudança do `g1-dump.cpp` está registrada aqui); sem commit nem push.


## Janela v2 real (14/11/2026, 19:51, 35 s): COMPLETA, números oficiais
- Critério `criterio-v2.txt` (sha em `CRITERIO-v2.sha256`), aprovado em revisão nível 2 (rodadas 207 e 208) e congelado antes de qualquer dado v2; sem `--com-extra`; voxtype parado e religado (`active`); GPU 3080 Ti a 370 W; pico de memória da GPU 11,1 GiB de 12 GiB.
- Portão C0 (`-ngl 0`): digest igual ao p1 da referência CPU. C1 (p1), C2 (p2) e C3 (repetição de C1): verificados imediatamente após cada dump (cobertura, contexto, finitude, camadas CPU 0..24 com diferença zero, fronteira dentro do limite). Veredito do analisador v2: COMPLETO.
- Determinismo: C3 idêntico a C1 bit a bit (4931 arquivos), e C1 e C2 do v2 idênticos aos do v1 bit a bit, como previsto: o v2 NÃO é prova independente da regra da fronteira (aplicado aos dumps v1, o analisador v2 já dava COMPLETO); ele traz a D1, a conduta corrigida e a confirmação do determinismo entre sessões.
- D1 (informativa, `GGML_SCHED_DEBUG=2`) confirma a causa do desvio na camada 25 (hipótese do rev-2 da rodada 206): as duas MUL_MAT do shared expert (`ffn_shexp-25` e `shared_expert_gate-25`) ficam na CPU, e SIGMOID, MUL (`ffn_shexp_gated-25`) e ADD (`ffn_out-25`) vão para a CUDA0, porque o consumidor está na camada 26 (GPU). Na camada 26 os cinco nós estão na CUDA0. Detalhe em `resultado-v2-20261114/d1-resumo.txt`.
- Ruído(i) oficial (máximo sobre p1 e p2, camadas >= 26 e logits): l_out abs_max 2,04e-1, rel_ref 4,79e-2, L2 relativo 5,29e-2, L2 por token 9,71e-2; logits abs_max 6,20e-1, L2 3,51e-2. Tabela por camada em `resultado-v2-20261114/RESULTADO.md`. Esta calibração não fixa k, atol nem k2 (isso é do `criterio.txt` do G2, que ainda não foi gravado).
- Limites: só dois prompts curtos (5 e 53 tokens) e um valor de `-ngl`; contexto longo e outros cortes não medidos; a parcela (ii) não é medida aqui. p2 virou caso de calibração, então não é mais caso final.
- Sem repetição automática; nova janela só por novo pedido e aval.
