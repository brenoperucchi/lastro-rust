# G4f: plano da medida do llama.cpp com o Groot Q8_0 na RTX 3080 Ti (preparação, sem GPU)

Objetivo: números de prefill e decode do llama.cpp, no mesmo p2 (53 tokens + 16 passos) e no mesmo p3 (2.217 tokens + 16 passos) do G-1, com o Groot-19B-A3B Q8_0 na 3080 Ti em 12 GB, para comparar com o motor Lastro da G4e (prefill 6,69 tok/s no p2 e 14,93 no p3; decode 18,88 e 14,34). É medida, não aprovação. Critério em `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`, anterior a todo o resto desta pasta).

Arquivos:
- `CRITERIO.md`: métricas, séries, regra de colocação (`--fit on --fit-target 1280`, sem `-ngl`/`--n-cpu-moe`), repetições, descarte do arranque frio, identidade do binário, SEM PROVA.
- `build-llamacpp-g4f.sh`: build novo do `llama-server` (commit e opções do build CUDA do G-1, sm_86, pasta nova). O build do G-1 não tem servidor.
- `janela-g4f.sh`: janela (perfil `base` ou `p3`), no molde da `janela-g4e.sh`.
- `analisa-g4f.py`: monta o pedido com os ids, extrai uma linha por pedido, resume por mediana; `autoteste` sem GPU.
- `IDS.sha256`: fixa `g1-p2/ids.txt` e `g1-p3/ids.txt`. `CONGELADO.sha256`: fixa tudo acima.

Passos (cada um com a aprovação que já existe: o 1 não toca a GPU; 2 e 3 estão cobertos pela delegação de 14/11 22:57):
1. Compilar o `llama-server` (uma vez, CPU/nvcc, `CUDA_VISIBLE_DEVICES` vazio). Comando e variáveis no cabeçalho de `build-llamacpp-g4f.sh`.
2. Janela `base`: `LASTRO_JANELA_PERFIL=base` (teto 600 s). Três séries, 1 pedido descartado + 5 medidos cada.
3. Janela `p3`: `LASTRO_JANELA_PERFIL=p3` (teto 900 s), só se a `base` não deu SEM PROVA por identidade ou infraestrutura.
4. Relatório (`RELATORIO.md`, depois dos dados): tabela por série, razão das medianas contra a G4e, diferenças de condição declaradas. Voltar ao Breno com os números e a proposta seguinte (G4f de KV 32/16 com números, ou plano da fase B).

Decisões tomadas no preparo (todas congeladas antes do dado):
- Colocação em 12 GB: o `--fit on` do próprio llama.cpp com margem 1280 MiB (1 GiB de folga mais 256 MiB de pouso, como na G4e). Nada de varredura de `-ngl` ou `--n-cpu-moe`.
- Três séries: S1 (KV F32, contexto 32.768, prefill em lote 512: as condições da G4e), S3 (KV F16, o padrão do llama.cpp, só contexto) e S2 (S1 com `-b 1 -ub 1`: prefill token a token, o modo atual do Lastro). Ordem fixa S1, S3, S2: a mais arriscada por último. Nenhuma é escolhida como "a melhor" depois do dado.
- Ferramenta: `llama-server` com `/completion` e ids (precedente do repo em `A2-LOTE-20261103/roda-cmp-llamacpp.sh`), porque o `llama-bench` só mede ids sintéticos e o roteamento dos experts depende dos tokens reais.
- Repetições: 1 descartado (p2) + 5 medidos no `base`; 1 descartado (p2) + 3 medidos no `p3` (2 na S2). Mediana como número da comparação.
- `-lm none` (sem mmap; `--no-mmap` não existe nesse commit) para os pesos já estarem na RAM; defesa de parse com `--version` antes do stop; teto 600 s (`base`) e 900 s (`p3`).

Riscos e pendências:
1. O `llama-server` precisa ser compilado (nvcc, alguns minutos) e a identidade I3 (`libggml-base` com o mesmo sha256 do G-1) só se confirma depois do build. Se o sha256 diferir, o roteiro recusa e a identidade precisa de uma decisão (não é contornada).
2. `-b 1 -ub 1` pode ser lentíssimo no servidor; a S2 roda por último, então um estouro do teto de 900 s no p3 só a atinge (fica SEM PROVA e S1 e S3 valem). Estimativa: 2.217 passos de 60 a 70 ms por pedido, cerca de 150 s, com 3 pedidos no p3 (1 descarte do p2 mais 2 medidos) mais cargas.
3. O llama.cpp não tem cache de experts; o `--fit` põe camadas inteiras de experts na CPU. A comparação mistura o motor e a colocação; está declarada, não é defeito.
4. `ignore_eos` true e 16 tokens: o servidor mede 15 passos em `predicted_ms` (o 1º token vem do prefill); tok/s = 15 / predicted_ms, a mesma conta do servidor e do Lastro. O decode do p3 do Lastro foi de 4 passos. Os checkpoints de contexto da GDN (padrão do servidor, mantido) entram dentro de `prompt_ms` e são declarados no relatório.
5. KV F32 com flash attention pode não ter kernel no llama.cpp; o log registra o que ele escolheu (`-fa auto`); sem FA o uso de VRAM sobe e o `--fit` manda mais experts para a CPU.
6. O `--fit` depende da memória livre no início (o desktop da 3080 Ti, voxtype parado). A base B fica registrada; duas janelas podem encaixar camadas diferentes, e o relatório mostra a colocação de cada uma.
7. Logs brutos do servidor ficam em `LASTRO_G4F_BRUTO` (fora do git, podem ter caminho pessoal); só o log saneado e a tabela entram no repositório. O roteiro não apaga nada.
8. Memória: o `-lm none` exige 24 GiB de RAM disponível; o roteiro recusa sem isso.

## Nota de versão (revisão 234)

A v1 do `CRITERIO.md` (sha256 `8d3336680fa529833c1b40e6a02bc028ac84580b38691f77fd431f00b1f7d5de`) foi corrigida ANTES de qualquer execução e de qualquer dado, por causa da opção inexistente `--no-mmap` no commit 0893ec98 (troca por `-lm none`), mais: decode medido em passos, ordem das séries S1, S3, S2, declaração dos checkpoints de contexto da GDN e defesa de parse. O hash novo está em `CRITERIO-ANTES-DE-DADOS.sha256`.

## Nota de versão (v3, antes de qualquer execução e de qualquer dado)

Mudanças pedidas pelo coordenador após a revisão 234: (1) a defesa de parse recusa qualquer rc diferente de 0 (inclusive timeout) ou saída sem linha `version:`; (2) `LASTRO_G4F_BIN` precisa ter o mesmo `realpath` que `$LASTRO_G4F_BUILD/bin/llama-server` (I2b); (3) o `resumo` recebe perfil e N por série e dá MEDIDO ou SEM PROVA por série, com estatística só de série completa; (4) autotestes novos em `test-janela-g4f.sh` (parse e guarda de caminhos) e no analisador (resumo de S2/p3). Hashes da v2, substituídos: `CRITERIO.md` fe740229b7fb8f387573fdfaa1d3f4c88613ecd90ab42821ba967f3cd73baf71, `janela-g4f.sh` b033b7de00a6b7eec0a6df92fc19dfc0513f6aec55d05f73937903eb731278ca, `analisa-g4f.py` e22c0be6be2bf202355ad0fe979b8a9c5b6685b8ff8e4e1989c7877ea9328419, `PLANO.md` 5931080aec6b2fd6769f2f4db6491052d63a91722bd6ed5fa6b67e3582a5984a. Arquivo novo: `test-janela-g4f.sh`.
