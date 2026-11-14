# Plano: modelo quantizado maior que a placa (versão final, 14/11/2026, sem código)

Pedido: `.herdr/DECISAO-BRENO-PROXIMA-FASE-MODELO-MAIOR-QUE-A-PLACA-20261114-1155.txt`. Mensagem direta do Breno às 12:21 (texto literal: "vamos rodar o mesmo modelo do strata na máquina da 5090"), registrada em `.herdr/DECISAO-BRENO-MENSAGEM-DIRETA-MODELO-STRATA-20261114-1221.txt`. Decisões do Breno sobre este plano: `.herdr/DECISAO-BRENO-PLANO-FASE-A-B-GROOT-STRATA-20261114-1255.txt` (seção 8). Consulta de design: `.herdr/ask/lastro-rust-7/`; revisões nível 2: rodadas 186, 187 e 188. Só plano; nada foi baixado, compilado ou rodado na GPU.

## 1. Modelo e placa

Fatos conferidos em leitura:
- **Groot-19B-A3B Q8_0** (`qwen35moe`): 20,2 GB segundo o plano de 31/10. O arquivo não está em disco aqui nem na máquina da 5090.
- **Modelo do Strata na máquina da 5090**: `Qwen3.8-Flash-Next` GSQ-RCO IQ3_S, 2 arquivos, 83,6 GB (54,8 + 28,8). O Strata usa ~30 GB da 5090 (32 GB). A máquina da 5090 tem 94 GB de RAM, com ~58 em uso hoje. Pela documentação do Strata, o GSQ-RCO não é só IQ3_S: o down dos experts usa Q2_0 (tipo 42) ou IQ4_NL, e há (a variante podada com `head_count_kv` especial é do modelo Coder e não se aplica a B). Fonte: documentação do Strata (`docs/DETAILS.md:196`: gate/up de IQ2_S a IQ4_XS, down IQ4_NL ou Q2_0; `README.md:64` confirma o arquivo de 54,8 GB). "IQ3_S" é o nome da mistura, não um tipo único. Ninguém abriu o cabeçalho do GGUF real.
- **llama.cpp local**: commit 0893ec9 (29/10), build pronto com `llama-eval-callback`, fonte tem `qwen35moe` (`src/models/qwen35moe.cpp`). Isso prova suporte no fonte e versão coerente, não que ele carrega esses dois GGUF.
- **Placa de medida**: RTX 3080 Ti, 12 GB, RAM local 94 GB. Regras que continuam valendo, para todo uso de GPU desta fase, inclusive a calibração do G-1: na 3080 Ti, trava de GPU (UUID aprovado por sha256 no código), teto de 1200 s por janela e modelo e portão de CPU; na 5090 da máquina grande, só pelo `janela-gpu-strata.sh`.

**Fato novo (rodada 187, conferido por mim em leitura):** o GGUF de B declara `general.architecture = qwen4exp` (lido no cabeçalho da parte 1 na máquina da 5090), e o Strata só aceita esse valor para ele (`include/strata/artifact/gguf_reader.hpp:578`). Pela documentação do Strata (`README.md:66`, `docs/DETAILS.md:742`): 48 camadas e 24.576 experts (512 por camada), todos em RAM pinned; a parte 2 (28,8 GB) é uma **tabela n-gram lida por linhas do SSD**, não carregada por inteiro; camada MTP própria para especulação. O llama.cpp local trata `qwen4exp` como arquitetura separada (`src/llama-arch.cpp:48`, `src/models/qwen4exp.cpp`). Logo **B não é `qwen35moe`**: reaproveita o núcleo (leitor GGUF, produto quantizado, cache de experts) e também a base GDN, conv com estado e shared expert do G2 (o fonte do llama.cpp mostra `qwen4exp` herdando o Gated DeltaNet do `qwen35moe`, `src/models/qwen4exp.cpp:448,277,299`). Operadores novos conhecidos pelo fonte do llama.cpp: hyper-connections (sem `output_norm`, `:44-48,187`), atenção esparsa QSA com indexador e pool de chaves (`:56-83`), PLE n-gram lido do SSD (o llama.cpp local aceita um só módulo PLE, `:94-96`; se o arquivo de B listar mais, a referência local recusa), MTP e 512 experts por camada. A lista final sai do inventário do G-1. Por isso A não é só ensaio do núcleo: valida operadores que B usa. Isso aumenta o esforço de B e reforça B como fase 2.

Duas pontas, com arquiteturas diferentes (A `qwen35moe`, B `qwen4exp`); só o núcleo é comum:
- **Ponta A: Groot Q8_0 na 3080 Ti.** 20,2 GB contra 12 GB de VRAM, experts entre RAM e GPU, sem parar produção. Toda a depuração da arquitetura acontece aqui.
- **Ponta B: o modelo do Strata na 5090 da máquina grande.** 54,8 GB residentes (parte 1) contra 32 GB de VRAM; a parte 2 (28,8 GB) fica no SSD. Cada execução com GPU para o Strata (teto 1200 s). Exige tipos que o motor não lê (segundo a documentação do Strata: gate/up de IQ2_S a IQ4_XS, down IQ4_NL ou Q2_0; a lista exata só sai do inventário do G-1), arquivo em 2 partes e RAM justa.

Os consultores divergiram sobre B (o rev-1 a manteria nesta fase como objetivo final; o rev-2 a faria fase seguinte). O Breno decidiu em 14/11 ~12:55: **A agora, B na fase seguinte** (seção 8). O inventário de B (só cabeçalho do GGUF) entra já no G-1, porque descobrir tarde um tipo misto ou uma arquitetura diferente invalidaria o desenho do cache.

## 2. O que falta no motor, em ordem

Hoje: só `granitemoe` em BF16; `Config::from_json` recusa outro `model_type` (`rust/moe-rt/src/model.rs:37`); sem GGUF; sem tipos quantizados; o caminho CPU dos experts recebe BF16 (`rust/moe-rt/src/cpu.rs:72` e `:108`); o cache cria uma cópia pinned de cada expert (`rust/moe-rt/src/cache/core.rs:137`).

| # | Entrega | Sem GPU | Tamanho |
|---|---|---|---|
| G-1 | **Portão de referência** (antes de código): hash e tamanho dos artefatos; baixar o Groot (com aval do Breno, hash conferido); rodar o llama.cpp local em CPU e guardar ids de token (`llama-tokenize`), ids greedy, logits de N passos, dump por camada em 2 ou 3 prompts (via `llama-eval-callback` ou patch de dump), traço de roteamento, avisos de chave desconhecida ou tensor não usado; inventário de A e de B (só cabeçalho, com hash dos arquivos): `general.architecture` literal, recursos arquiteturais obrigatórios, função e tamanho dos tensores de cada parte, quais entram no caminho de inferência com MTP desligado, e tipos por tensor; para B, também a contagem de módulos PLE e as chaves `qwen4exp.*` de hyper-connections e do indexador; MTP/especulação desligados. **Identidade da referência:** commit do llama.cpp, sha256 dos binários e bibliotecas usados, flags de build e arquitetura CUDA, diff do patch de dump se houver; conferida de novo antes de cada comparação (rebuild invalida a calibração). | sim | curto |
| G0 | Leitor GGUF: metadados, índice de tensores, leitura por `read_at` (o mmap fica para o G3b, que herda esse item), offsets e alinhamento, arquivos em partes, tabela de tipos extensível com recusa explícita, mapa de camadas recorrentes e parâmetros SSM lidos do arquivo (nada de 40 camadas e 128 experts fixos). Regressão contra os Granite BF16 em disco; fixtures de parte faltando, tensor duplicado e tipo sem suporte. | sim | pequeno |
| G1c | Q8_0 e tensores F32/F16 em CPU: dequant e produto matriz-vetor **direto dos blocos**, com scratch limitado (expandir o modelo inteiro para BF16 não é aceitável). **Decisão do exec (portão antes de gravar o k): não imitar** a requantização da ativação do ggml (Q8_0 na CPU, Q8_1 na CUDA); o motor multiplica com a ativação em F32, e a diferença é medida como parcela própria da tolerância (seção 3, item 1). Imitar daria comparação mais apertada, mas copiaria um detalhe de implementação da referência. O Breno pode inverter na aprovação. | sim | médio |
| G2 | `qwen35moe` em CPU, por operador, bloco e sequência: atenção com porta (Q e gate juntos na projeção), Q/K norm, RoPE parcial, camada Gated DeltaNet **recorrente** token a token (também no prefill; chunked só se a medida pedir), conv com estado, shared expert, roteador de 128 experts, `lm_head` separado. Comparado ao dump do G-1, usando ids de token do llama.cpp. Testes de continuidade, de mudança de divisão em chunks e de reset do estado. | sim | grande, dividido em 3 ou 4 entregas |
| G5 | Tokenizador do GGUF (BPE embutido, tokens especiais, pré-tokenização, leitura do texto do template), conferido contra o `llama-tokenize`. Fora do caminho crítico de G2. | sim | médio |
| G5b | Renderização do chat template do Groot (Jinja ou renderização fixa do template do Qwen3.5), conferida contra o `POST /apply-template` do `llama-server` como oráculo. Dividido do G5 por decisão do Breno de 14/11/2026 (`.herdr/DECISAO-BRENO-CALIBRACAO-V2-CRITERIO-F32-KV-G5B-20261114-1858.txt`), sem mudar escopo nem prazo, fora do caminho crítico. | sim | pequeno |
| G3a e G3b | Cache de experts quantizados (G3a: simulador com tamanhos reais; G3b: cache real): orçamento em bytes (slots só como diagnóstico), pools por classe de tamanho vindos do inventário real por (camada, tensor), fatia contígua por expert, backing em mmap com staging pinned limitado (sem duplicar o modelo), proteção de expert em uso e geração. Simulador com tamanhos reais. | simulador sim | médio |
| G1g | Kernel GPU Q8_0, teste isolado do kernel com cabeça 256. | não | médio |
| G4 | Integração no motor (`motor/`): KV de cabeça 256 só nas camadas de atenção, estado GDN e conv em F32 por camada linear, orçamento de VRAM completo, regressão Granite preservada. | parcial | médio |
| B-x | **Fase 2, com aprovação própria e novo plano depois do inventário do G-1:** arquitetura `qwen4exp` (operadores adicionais: hyper-connections, atenção esparsa QSA com indexador, PLE n-gram, n-gram/PLE lido do SSD por linhas, MTP desligado na primeira comparação), dequant dos tipos inventariados, GGUF em 2 partes sobre o leitor do G0, janela, corretude, memória e velocidade. Se o inventário confirmar `qwen4exp` (já visto no cabeçalho), a estimativa vira "muito grande"; se mostrar algo diferente, o plano de B é refeito antes de qualquer código. | dequant sim | muito grande |

Ordem: G-1, G0, G1c, G2 (e G5 em paralelo), G3a (simulador), G1g, G3b (cache real, entrega revisada à parte), G4. Cada entrega com revisão nível 2 e commit próprio.

## 3. Critério de pronto, verificável

Correção do rascunho 1: "diferença só de ordem de soma" era falso. O ggml requantiza a ativação antes do produto, então Q8_0 contra Q8_0 também difere por isso, e o top-k de experts pode mudar na fronteira.

1. **Tolerância com origem.** Antes de rodar o nosso motor, medir o ruído da própria referência (llama.cpp CPU contra llama.cpp CUDA com `-ngl` parcial, no mesmo GGUF e nos mesmos prompts). A calibração tem duas parcelas, ambas com origem e roteiro reproduzível sem GPU quando possível: (i) o ruído entre backends; (ii) o efeito **acumulado** da requantização, medido de ponta a ponta (não por camada isolada, que só dá erro local). Para isso a referência CPU do G2 ganha um **modo de teste emulado** que aplica `quantize_row_q8_0` à ativação antes do produto Q8_0; o motor continua em F32. Três comparações: (a) modo emulado contra llama.cpp CPU, ponta a ponta, com `limite = max(atol, k × ruído(i))` (teste apertado de arquitetura, tem de passar antes de (c)); (b) modo F32 contra modo emulado, no mesmo motor, nos casos de calibração, dando o efeito acumulado por camada e nos logits; (c) aceitação do motor F32: F32 contra llama.cpp ≤ `max(atol, k × ruído(i)) + k₂ × (ii)(b)`. `atol`, `k`, `k₂`, denominador do erro relativo e correspondência de camadas fixados antes da validação no `criterio.txt` do G2, sem ambiguidade sobre o que entra no `max`; ruído zero não significa igualdade exata (se um operador exigir bit a bit, é teste separado e declarado). Na calibração (i) fixar e registrar a opção do llama.cpp `--no-op-offload` (o offload de operações do host é ligado por padrão e mexe até em camadas na CPU durante o prefill); só com ela ligada as camadas anteriores ao início do offload dão diferença zero, e a linha de comando completa vai na identidade da referência do G-1. Métricas: erro máximo e relativo dos logits por passo e das ativações por camada. Casos de calibração separados dos finais. NaN e Inf reprovam.
2. **Sequência forçada.** Os dois motores recebem os mesmos ids a cada passo; comparar logits, saídas de bloco, estado GDN e conv, ids e pesos dos experts.
3. **Geração livre greedy, só até a primeira divergência.** Ids idênticos no prefixo comum da suíte congelada. Se a primeira divergência ocorrer com margem top-1/top-2 da referência abaixo de um limiar gravado antes, é aceita; em margem larga, reprova. Aceita a divergência, registrar posição, margem e tamanho do prefixo concordante e encerrar a comparação dos sufixos livres (contextos já diferentes não provam erro do motor); os passos seguintes se validam pela sequência forçada do item 2. Relatar tokens concordantes por prompt.
4. **Perplexidade** (`llama-perplexity`) num texto fixo, diferença relativa máxima gravada antes (pega erro pequeno e sistemático que o greedy esconde).
5. **Contexto longo:** pelo menos um prompt de alguns milhares de tokens (estado GDN e RoPE parcial só falham tarde); prefill inteiro igual a prefill em chunks; reset entre prompts.
6. **Roteamento:** top-k de experts por camada e passo contra o traço do G-1; divergência em margem larga é bug do roteador.
7. **Maior que a placa:** pico de VRAM medido de fora (nvidia-smi ou NVML), bytes de experts copiados coerentes com os acertos, tráfego útil depois da carga inicial, working set maior que o cache em ao menos duas capacidades (faltas e despejos); major faults, swap e tempo de carga registrados à parte.
8. **Velocidade (só depois de 1 a 7):** decode e prefill contra o llama.cpp com o mesmo GGUF Q8_0, mesma placa, orçamento total igual e `--cpu-moe` ou `-ncmoe` declarado; mesmos threads e afinidade; execuções intercaladas; contexto curto e longo; TTFT, custo de prefill por token e decode, com carga e aquecimento separados; hipóteses e tetos gravados antes, como na F2E. Pode sair pior que o llama.cpp: o critério é medir e relatar.

Condição de parada: se o llama.cpp local não carregar o Groot ou não despejar as camadas (G-1), a fase volta ao Breno antes de qualquer código.

## 4. Memória (o ponto que mais pode inviabilizar)

- **VRAM total**, não só slots: pesos densos residentes, shared experts, slots, KV (soma por camada de atenção de tokens × kv_heads × (dim_k + dim_v) × bytes, só nas camadas de atenção), estado GDN e conv, scratch de prefill, buffers CUDA. Se o residente mínimo de A não deixar slots úteis, rever A antes dos kernels.
- **RAM na ponta B:** a parte 1 (54,8 GB, experts em RAM) é a carregada; a parte 2 (28,8 GB, tabela n-gram) fica no SSD e é lida por linhas, então 83,6 GB não é o residente. Distinguir sempre bytes no disco, pesos residentes, tabela sob demanda e custo de inicialização (GB ou GiB, uniformizar), contra 94 GB. O que ficar residente na GPU não precisa ficar em RAM depois do upload (mmap sem reter as páginas). O risco real é o page cache expulsar experts frios durante o decode, o que vira leitura de disco sem erro visível: medir major faults com teto gravado antes; `mlock` só do que fica em RAM, se o limite permitir. A referência roda em sequência, nunca junto do Lastro.
- Medir a leitura sequencial do arquivo de B (só leitura, sem parar o Strata, em horário de folga) antes de pedir a primeira janela: carregar 83 GB consome parte do teto de 1200 s.

## 5. Riscos

1. Tipos misturados por expert (gate/up e down, e talvez por camada): tamanhos de fatia diferentes, pools por classe; alinhamento (bloco Q8_0 = 34 bytes, IQ3_S = 110), sem supor leitura alinhada em 16.
2. G2 é arquitetura nova inteira; o GDN tem pouca documentação além do código de referência (llama.cpp e Strata, ambos MIT).
3. Referência: o build de 29/10 pode recusar ou ignorar em silêncio chaves novas do Groot (`nextn_predict_layers`, MTP); o G-1 confere os avisos. Para B, se o llama.cpp não carregar o GSQ-RCO (Q2_0, variante podada), a única referência de ids passa a ser o Strata, o que precisa de aval.
4. KV de cabeça 256 nunca foi exercitado nos kernels de atenção do motor; a porta da atenção dobra a projeção Q e o layout é fonte clássica de erro silencioso.
5. Roteador de 128 experts nunca testado em nenhum dos dois motores.
6. Groot Q8_0 não está em disco: download de 20 GB com aval e hash.
7. Ponta B: cada depuração com GPU custa produção parada; o envelope precisa da melhoria de polling de `is-active` (item 1 de `.herdr/MELHORIAS-ADIADAS.md`) antes da primeira janela.
8. Repositório público: nada de caminho de máquina, UUID da 5090 ou nome do computador em commit.

## 6. Esforço

Sem prazo prometido. G-1 e G0 curtos; G1c médio; G2 é o grosso (várias rodadas de revisão, como A1 e F2E); G3, G1g e G4 médios; fase 2 (B) muito grande. Cada item é entrega separada, com saída verificável.

## 7. O que se mede sem GPU

Referência do llama.cpp em CPU (ids, logits, dump por camada, traço de roteamento, ruído CPU contra CUDA parcial usa a GPU local e é a única exceção, com a regra da 3080 Ti); leitor GGUF contra os Granite; dequant e produto Q8_0 contra o ggml; G2 inteiro camada a camada; tokenizador; simulador do cache com tamanhos reais e o traço do G-1; inventário de tipos de B (cabeçalho, na máquina da 5090, sem parar o Strata); leitura sequencial do arquivo de B.

## 8. Decisões do Breno (14/11, ~12:55, registradas em `.herdr/DECISAO-BRENO-PLANO-FASE-A-B-GROOT-STRATA-20261114-1255.txt`) e o que fica aberto

Decididas:
- **(a)** Fase atual = ponta A (Groot Q8_0 na 3080 Ti). B (o modelo do Strata, `qwen4exp`, na 5090) é fase seguinte, com aprovação própria e plano novo depois do inventário. O cabeçalho do GGUF de B já é lido no passo inicial (G-1). A mensagem das 12:21 é o destino, não uma ordem de pular A.
- **(b)** Pode baixar o Groot-19B-A3B Q8_0 (~20,2 GB) da fonte oficial do modelo, conferindo o hash antes de usar; o arquivo fica fora do git.
- **(c)** Na fase B, o Strata é a referência de corretude e de velocidade (o llama.cpp segue como base na fase A e como referência adicional). Cada medição para e religa o Strata só pelo `janela-gpu-strata.sh`, avisando o coordenador do horário antes.

Aberta, para a aprovação final do plano:
- **(d)** Ativação em F32 sem imitar a requantização do ggml (recomendação do exec) ou imitar (comparação mais apertada, mas copia um detalhe da referência)? Sem resposta, vale a recomendação.

A etapa "espera extra com pouca memória" fica aberta, sem prioridade. Sem push.
