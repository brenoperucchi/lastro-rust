# G4f: critério da medida do llama.cpp com o Groot-19B-A3B Q8_0 na RTX 3080 Ti (escrito e com hash registrado ANTES de qualquer dado)

Isto é uma MEDIDA, não uma aprovação. Não existe limite de velocidade e não existe REPROVA por número. O resultado são tabelas de tok/s do llama.cpp, no mesmo p2 e no mesmo p3 do G-1, para compararem com o motor Lastro medido na G4e (`qual-runs/G4E-FECHAMENTO-GPU-20261115/RELATORIO.md`). A razão Lastro/llama.cpp só é escrita no relatório, depois, a partir das duas medidas.
Decisão de origem: `.herdr/DECISAO-BRENO-FIM-FASE-A-PUSH-E-MEDIDA-LLAMACPP-20261115-0612.txt` (item 2). Janela da 3080 Ti coberta pela delegação de 14/11 22:57. Push, 5090/Strata, KV 32/16 e escopo continuam com o Breno.
Ordem dos arquivos: este arquivo foi escrito antes do roteiro, do analisador e de qualquer dado. O sha256 dele está em `CRITERIO-ANTES-DE-DADOS.sha256`. Depois, `CONGELADO.sha256` fixa tudo que a janela usa. Nada daqui é editado depois de existir dado.

## 1. O que se mede

Binário `llama-server` do llama.cpp (a identidade está na seção 5), um processo NOVO por série, pedido `POST /completion` com `prompt` = ARRAY de ids (os mesmos ids do G-1, lidos de `g1-p2/ids.txt` e `g1-p3/ids.txt`, fixados por `IDS.sha256`; tokenização idêntica por construção), `n_predict` 16, `temperature` 0, `top_k` 1, `seed` 0, `cache_prompt` false, `ignore_eos` true (o decode tem de dar 16 passos como o p2 do Lastro), `return_tokens` true, `stream` false.
- **p2** (perfil `base`): 53 tokens de prefill, depois 16 tokens gerados. É o perfil base da G4e.
- **p3** (perfil `p3`): 2.217 tokens de prefill, depois 16 tokens gerados.

Métricas, por pedido, a partir do objeto `timings` da resposta (nada é recalculado por outro relógio):
- **M1 prefill tok/s** = `prompt_n / (prompt_ms / 1000)`; confere `prompt_n` com 53 ou 2.217 (outro valor é SEM PROVA do pedido).
- **M2 decode tok/s, medido em PASSOS** = `(predicted_n - 1) / (predicted_ms / 1000)` e `ms por passo` = `predicted_ms / (predicted_n - 1)`; `predicted_n` tem de ser 16. O 1º token gerado sai dos logits do prefill (de graça), então `predicted_ms` cobre só os 15 passos de decode; é a mesma conta do servidor (`n_gen_steps = n_gen - 1`) e a do Lastro (passos de decode). Os campos crus `predicted_per_second` e `predicted_per_token_ms` da resposta vão no TSV como conferência e devem bater com os calculados até o arredondamento. No p3 o Lastro mediu 4 passos de decode; aqui são 15 (a velocidade de decode quase não depende disso).
- **M3 tempo de parede do pedido** (curl, ms), só relato.
- **M4 carga** (da partida do processo até `model loaded`/`/health` 200), só relato, não comparável com a carga do Lastro.
- **M5 colocação**: linhas do log do servidor sobre o `--fit` (camadas na GPU, tensores de experts na CPU), tamanhos de buffer e KV; VRAM usada (nvidia-smi, MiB) depois da carga e depois de cada pedido, menos a base de outros processos (a mesma conta da G4e, `B`).
- **M6 ids gerados contra o dump**: os 5 primeiros ids gerados comparados com os `argmax` dos passos 0 a 4 de `ids.txt`. Divergência é relato (`ids5=DIVERGE`), nunca descarta nem reprova: a série de KV F16 pode divergir sem ser defeito, e a de F32 divergir é informação para a comparação.

Resumo por série e perfil: **mediana**, mínimo e máximo dos pedidos medidos; a mediana é o número da comparação. Todas as medidas ficam na tabela, inclusive a primeira medida (que mostra se sobrou arranque frio). Nenhuma medida é retirada depois de vista.

## 2. Séries (fixas, declaradas antes do dado; as três rodam em toda janela, nesta ordem fixa: S1, S3, S2; a série cara, a de `-ub` mínimo, vai por último, e um estouro do teto nela só afeta a própria S2)

Comum às três: `-m <groot>`, `-t 8`, `-np 1`, `-c 32768`, `-lm none` (`--load-mode none`: sem mmap, pesos na memória desde a carga e sem falta de página no meio da medida; `--no-mmap` não existe no commit 0893ec98), `--no-webui`, `--host 127.0.0.1`, `--no-warmup` NÃO usado (o aquecimento padrão do servidor fica ligado), `-lv 4` (log em trace, escrito de forma assíncrona; é condição medida e vale nas três séries, porque o log padrão não traz `--fit`, KV, `flash_attn` nem `n_ubatch`), `--fit on --fit-target 1280` e **nenhum `-ngl` e nenhum `--n-cpu-moe`**.
- **S1 (principal, mesmas condições do Lastro)**: `--cache-type-k f32 --cache-type-v f32`, `-b 2048 -ub 512` (o prefill em lote padrão do llama.cpp).
- **S2 (prefill token a token no cálculo, o modo do Lastro hoje; roda por último)**: igual à S1, com `-b 2 -ub 1`. O cálculo é de 1 token por micro-lote (`n_ubatch = 1`, conferido no log do ensaio); `n_batch = 2` existe só porque `-b 1` aborta na carga deste commit (a sonda de carga usa 2 tokens: `get_sub_batch: failed to add token`, `common/common.cpp`). `-b 2 -ub 1` carregou e respondeu um pedido no ensaio de CPU, sem janela. Se o servidor recusar ou abortar a S2, ela é SEM PROVA e as outras seguem.
- **S3 (contexto: o padrão do llama.cpp)**: `--cache-type-k f16 --cache-type-v f16`, `-b 2048 -ub 512`. Mostra o que o llama.cpp faz sozinho com KV de 16 bits; a decisão de KV 32/16 do Lastro continua com o Breno.

`-c 32768` e KV F32 são as condições da G4e (contexto 32.768 em F32). `-fa` fica no padrão (`auto`) e o log registra o que o llama.cpp escolheu. **Checkpoints de contexto da GDN: decisão do exec, manter o padrão do servidor (sem `-ctxcp 0`).** O Groot tem memória recorrente (GDN) e, nesse commit, o servidor cria checkpoints de contexto durante o prefill mesmo com `cache_prompt` false; isso adiciona um lote a mais e uma cópia de estado DENTRO de `prompt_ms`. Fica declarado aqui e no relatório: o prefill do llama.cpp medido inclui os checkpoints de contexto.

**Defesa de argumentos (roteiro, antes do stop do voxtype):** para cada série, o roteiro roda `llama-server` com os argumentos COMPLETOS e `--version` no fim, com a GPU escondida; qualquer falha de parse (rc diferente de 0, inclusive timeout, ou saída sem linha `version:`) recusa a janela inteira antes de tocar na GPU.

## 3. Como o Groot cabe em 12 GB no llama.cpp (a decisão, declarada antes do dado)

O Groot Q8_0 tem 20,2 GB; não cabe inteiro nos 12 GB da placa. A configuração NÃO é escolhida olhando velocidade e NÃO há varredura de `-ngl` ou de `--n-cpu-moe`. A regra é o **mecanismo do próprio llama.cpp, `--fit on`**, com margem fixa **`--fit-target 1280` MiB** (1 GiB de folga mais 256 MiB de pouso, os mesmos números da G4e) e com `-ngl` e `--n-cpu-moe` NÃO informados, para o `--fit` poder decidir (ele só ajusta o que não foi dado). O `--fit` olha a memória livre no início, que já desconta o desktop (equivalente à base `B` da G4e), e manda para a CPU os tensores de experts das camadas que não couberem; o resultado dele (camadas e tensores na CPU) vai para o log e para o relatório como M5. Cada série decide a sua própria colocação com a mesma regra. Se o `--fit` falhar ou o servidor não subir, a série é SEM PROVA e NÃO se tenta outro `-ngl` nem outra margem (corrigir abre etapa nova com critério novo).
Diferença estrutural declarada: o llama.cpp não tem cache de experts (o do Lastro guarda os experts mais usados de todas as camadas nos 6,9 GiB da sobra; o llama.cpp deixa camadas inteiras de experts na CPU). É parte do que se compara, não um defeito da medida.

## 4. Repetições e arranque frio

Cada série sobe UM processo novo (carga fria do processo; o GGUF já está no cache de páginas). Sequência por série:
1. um pedido **descartado**: os ids do p2 (53 tokens, 16 passos), em toda série e em toda janela, que aquece grafos CUDA, JIT e caminhos de código (o aquecimento padrão do servidor roda antes);
2. pedidos **medidos**: perfil `base` = **5** pedidos do p2 em cada série; perfil `p3` = **3** pedidos do p3 na S1 e na S3 e **2** na S2 (o p3 token a token é longo).
O descarte é só o pedido do item 1 e é fixo. Mesmo `seed`, `cache_prompt` false, então cada pedido refaz o prefill inteiro. Sem repetição da janela depois de ver dado; sem troca da regra de descarte.

## 5. Identidade do binário (conferida pelo roteiro ANTES de abrir a GPU; falha = SEM PROVA)

Contra a identidade do G-1 e da calibração CUDA (`qual-runs/G1-REFERENCIA-20261114/identidade-referencia.txt`, `qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/identidade-referencia-cuda.txt` e `BINARIOS-CUDA.sha256`). O build do G-1 tem só `llama-completion`, `llama-tokenize`, `llama-eval-callback` e `llama-perplexity`; o `llama-server` vem de um build NOVO, em pasta nova, com as mesmas opções (`build-llamacpp-g4f.sh`). Conferências:
- I1: árvore do llama.cpp no commit `0893ec98f5eafad36a43a72cd1c3723d72b0d03a`, sem alterações (`git status --porcelain` vazio);
- I2: `CMakeCache.txt` do build novo igual ao do build CUDA do G-1 nas chaves `CMAKE_BUILD_TYPE`, `CMAKE_CUDA_ARCHITECTURES` (86), `GGML_CUDA`, `GGML_NATIVE`, `GGML_LLAMAFILE`, `GGML_CPU_REPACK`, `GGML_CUDA_FA`, `GGML_CUDA_GRAPHS`, `LLAMA_CURL`, `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER`, `CMAKE_CUDA_COMPILER`, `CMAKE_CUDA_HOST_COMPILER`, `CMAKE_C_FLAGS`, `CMAKE_CXX_FLAGS`, `CMAKE_CUDA_FLAGS`;
- I3: `libggml-base.so.0.28.0` do build novo com o MESMO sha256 do `BINARIOS-CUDA.sha256` (a2c1bd7a...);
- I4: os sha256 de `libggml-cuda`, `libggml-cpu`, `libllama` e `libllama-common` do build novo são REGISTRADOS e comparados com o `BINARIOS-CUDA.sha256`; diferença não bloqueia (o G-1 já registrou que o `libggml-cpu` difere com as mesmas opções) e vai para o relatório como diferença declarada;
- I2b: o `LASTRO_G4F_BIN` tem de ter o mesmo `realpath` que `$LASTRO_G4F_BUILD/bin/llama-server`; senão o roteiro recusa antes de executar o binário (o binário conferido é o executado);
- I5: sha256 do `llama-server` e a saída de `llama-server --version` (com a GPU escondida) registrados;
- I6 (prova pela placa, não pelo log do servidor, que não imprime a placa neste build): depois da carga, `nvidia-smi -i <uuid da 3080 Ti> --query-compute-apps=pid,name` tem de listar o PID do servidor que o roteiro subiu, e a VRAM usada tem de estar acima da base B; senão a série é SEM PROVA. O UUID vem de variável de ambiente e não entra em log.
- I7: sha256 do GGUF do Groot = `7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882` (o do G-1).
Arquitetura CUDA: sm_86 (a 3080 Ti é 8.6); o build de 10/11 em `build/` da árvore do llama.cpp (sm_86+89) NÃO é usado.

## 6. Janela

Uma execução por perfil (`base`, `p3`), roteiro `janela-g4f.sh`, uma delegação coberta de 14/11 22:57: UUID da 3080 Ti por variável (nunca a 5090), teto TOTAL (padrão e máximo): **`base` 600 s, `p3` 900 s**, voxtype parado e religado, lista de processos de computação VAZIA depois do stop, log novo por execução (`noclobber`), saída do log sem UUID, IP nem caminho pessoal, manifestos. INÍCIO e FIM ao coordenador. Perfis `base` e `p3` rodam em janelas separadas, na ordem `base` e depois `p3`. O p3 só roda se o `base` não deu SEM PROVA por identidade ou por infraestrutura.

## 7. Resultado

Não há APROVA nem REPROVA. Cada série/perfil termina como:
- **MEDIDO** (decidido por série pelo `resumo`, que recebe o perfil e o N esperado): a série tem os pedidos de seq 0 (descartado) a N, cada um uma vez, e todos os pedidos (inclusive os medidos) voltaram HTTP 200, `prompt_n` e `predicted_n` certos, `timings` presentes; entra na tabela com mediana, mínimo e máximo. Série sem linhas, interrompida ou com pedido inválido é SEM PROVA e NÃO ganha estatística (os dados parciais ficam só no TSV bruto); uma série completa anterior continua MEDIDO quando a seguinte falha.
- **SEM PROVA**: identidade (seção 5) não confere; GPU ocupada ou placa diferente da esperada; `CONGELADO.sha256` ou `IDS.sha256` não conferem; servidor não subiu ou `--fit` falhou; pedido sem HTTP 200, sem `timings` ou com `prompt_n`/`predicted_n` errado; estouro do teto; voxtype não religado (falha de infraestrutura, relatada). Uma série SEM PROVA não impede as outras e não se repete.
Temperatura da placa acima de 80 C em qualquer amostra vira a marca `TEMP-ALTA` no relatório (relato, sem descarte). O relatório declara, junto da razão, as diferenças de condição: checkpoints de contexto da GDN dentro do prefill do llama.cpp, cache de experts (Lastro) contra camadas na CPU (llama.cpp), prefill em lote de 512 contra token a token no cálculo (S1 contra S2; `n_batch = 2` só pela sonda de carga), 15 contra 4 passos de decode no p3 e o KV F32 contra F16 (S3).
