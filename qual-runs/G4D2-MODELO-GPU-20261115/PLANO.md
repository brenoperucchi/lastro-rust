# G4d2: forward do modelo completo na GPU, plano (15/11/2026)

Segunda metade da G4d (a primeira, a camada completa, é a `qual-runs/G4D-FORWARD-GPU-20261115/`, aprovada em 15/11 com 25.644 medidas e nenhuma acima do limite). Decisões técnicas por delegação do Breno de 14/11 22:57. Ficam com o Breno: KV de 32 ou 16 bits, 5090, Strata, push, e a decisão sobre o p3 (abaixo).
Nesta etapa NÃO se rodou nada na GPU (`CUDA_VISIBLE_DEVICES` vazio), nem 5090, nem Strata, e não houve commit nem push. O que existe: módulo, testes, critério, referências e calibração em CPU, roteiro e congelamento. A janela da 3080 Ti é uma etapa à parte, com aval.

## O que a G4d2 mede

O que a G4d1 deixou de fora e o desenho da G4d (`PLANO.md` da G4d1, seção "Divisão em duas medidas") reservou à segunda medida: (B) o modelo completo, sem teacher forcing.

| | G4d1 (feita) | G4d2 (esta) |
|---|---|---|
| entrada de cada camada | `l_out` da camada anterior no DUMP | saída da PRÓPRIA GPU na camada anterior (40 camadas encadeadas) |
| começo | `model.input_embed` do dump | embedding da GPU (tabela Q8_0 na VRAM) |
| fim | `l_out` | `output_norm`, `lm_head` Q8_0 (248.320 linhas), logits, argmax |
| referências | CPU F32 `forward_token_traco` e dump | CPU F32 `Modelo::avanca_traco` (cascata) e dump (`result_norm`, `result_output`) |
| calibração (só p1/p2, em CPU) | por camada, com oráculo f64 da camada | oráculo f64 do MODELO inteiro (cascata) e CPU contra o dump |
| casos | p1, p2, p4 | p1, p2, p4 (p4 cego, nunca visto pela calibração); p3 fora (ver abaixo) |

Medidas (ver `CRITERIO.md`): embedding (107 tokens, bit a bit contra o CPU), por (token, camada) `topk_ids` e `l_out` contra o CPU encadeado (4.280 cada), por passo `result_norm`, `logits`, `logit_abs` e `argmax` contra o CPU e contra o dump (15 passos): **8.894 medidas**. Deriva por camada contra o dump e roteamento GPU contra dump e CPU entram como RELATO, como no G2.

## O módulo `modelo_gpu.rs`

- `DimsModelo` e `PesosModelo`: n_embd, vocabulário, 40 camadas, intervalo de atenção 4, as dimensões de GDN, atenção e MoE da G4d1. `valida` confere tudo com aritmética verificada (`checked_*`, tabela do vocabulário até 2 GiB porque o kernel Q8_0 usa índices `i32` de byte) e devolve `ErroModeloGpu`, nunca pânico (testado com `usize::MAX`, `u32::MAX`, `n_vocab` 0 e 1, eps NaN, F16).
- `ModeloGpu::novo` sobe a tabela de embedding, `output_norm`, `lm_head` e as 40 `CamadaGpu` da G4d1 (sem alterar o código dela), com UM `CamadaRascunho` e UM cache de experts do G3b atravessando as camadas (o chamador cria o cache). Confere, na construção, que a VRAM de pesos medida pelos tensores é igual à declarada.
- Embedding: a linha Q8_0 é copiada da tabela da VRAM (cópia device para device, dentro dos limites conferidos) e dequantizada no host pela MESMA função do CPU, então é idêntica bit a bit à do CPU. Nenhum kernel novo nesta etapa: `output_norm` usa `cam_rms` (N = 2048) e o `lm_head` usa `gemv_q8` do G1g (BM 8); `tests/modelo_gpu_compila.rs` confere que as duas formas compilam e que o IR não tem operação aproximada.
- `prefill(ids)` e `decode(id)`: token a token como o CPU; só o último token do prefill e o token do decode rodam `output_norm` e `lm_head`. O contador de gerações do cache é do modelo e só cresce.
- Erro em vez de pânico, estado seguro: recusas de entrada (sequência vazia, id fora do vocabulário, passa da capacidade do KV) acontecem ANTES de qualquer lançamento, com a sequência conferida por inteiro, e não mudam estado nem inutilizam. Um erro depois do primeiro lançamento de um token inutiliza o modelo (`Inutil`) até `reset`, porque parte das camadas já andou. Cada fronteira conferida como finita (embedding, `result_norm`, logits, e as de cada camada na G4d1).
- `reset` marca o modelo como inutilizado ANTES de resetar a primeira camada e só tira a marca depois que as 40 deram certo (a mesma ideia do `reset` da camada, agora para o conjunto).
- VRAM de pesos contada com `DimsModelo::bytes_vram_pesos`: tabela de embedding, `output_norm`, `lm_head` e, por camada, tudo que `DimsCamada::bytes_vram_pesos` conta (normas, projeções, alpha e beta, núcleos da GDN e da atenção, roteador, shared expert). Teste de CPU: igual, byte a byte, à soma dos tensores do índice do GGUF (tudo que não é expert das 40 camadas, mais os três globais). Esta é a conta de PESOS; o pico real (workspace, KV, contexto CUDA) é da G4e.

## Referências e calibração (CPU, sem GPU)

`g4d2_gera_referencia_cpu` roda o `Modelo` F32 sobre p1, p2 e p4 (nove arquivos fora do repositório, `REF.sha256`) e, só em p1 e p2, o oráculo f64 do modelo inteiro (camada a camada sobre todos os tokens, com os ids de experts do CPU) e a comparação do CPU com o dump. `agrega-calib.py` junta p1 e p2 em `calib-g4d2-p1p2.tsv` (168 chaves). Em p4 o gerador só grava a referência. O critério foi escrito e seu sha256 gravado (`CRITERIO-ANTES-DA-CALIBRACAO.sha256`) antes de gerar qualquer um desses dados. Números da calibração: `RESUMO-CALIBRACAO.md`.

## Tempo estimado da janela

A G4d1 fez 4.280 tokens-camada em 17 s (18 s os dois testes). Aqui são os mesmos 4.280 tokens-camada mais 15 `lm_head` (540 MB lidos por passo), o embedding, subir 2,6 GB de pesos (duas vezes, uma por teste) e as passagens do teste de erros (cerca de 5 sequências curtas e uma de 64 tokens, com `reset` entre elas). Estimativa: 60 a 150 s no total, abaixo do teto de 300 s. É estimativa, não medida; estourar o teto é REPROVA, sem repetição.

## Decisões e pendências

- **Do Breno**: (1) p3 (2.217 tokens): token a token daria cerca de 350 s, acima do teto de 300 s, e o dump do p3 só tem `result_output`; fica fora desta janela e entra depois da G4e (prefill em lote) ou numa janela própria com teto maior; o critério declara a exclusão. (2) A janela em si (aval), 5090, Strata, push, KV 32 ou 16 bits.
- **Registrado**: o `lib.rs` ganhou uma linha (`pub mod modelo_gpu;`), então o `lib.rs` congelado no `CONGELADO.sha256` da G4d1 deixa de conferir só por essa linha (os demais 25 arquivos da G4d1 e os manifestos de G2, G2d, G4a, G4b e G4c seguem íntegros). O `CONGELADO.sha256` da G4d2 fixa o `lib.rs` novo.
- **Risco declarado no critério**: limite D calibrado com 10 passos; sem proxy F32 em árvore do modelo inteiro (só da camada, na G4d1); K_C = 8 e K_D = 2 como antes. Se a GPU errar mais que isso, é REPROVA e vale.
- Pendente de outras etapas: janela de GPU, revisão nível 2 do critério e do código, G4e (velocidade, VRAM medida, prefill em lote, regressão do Granite, p3).

## Arquivos

Código `rust/moe-rt/src/modelo_gpu.rs` (e `pub mod modelo_gpu;` em `lib.rs`); testes `tests/modelo_gpu.rs` (gerador CPU, oráculo f64 do modelo, regras puras, 15 testes de CPU, 2 testes de GPU ignorados sem `LASTRO_GPU_TESTES=1`) e `tests/modelo_gpu_compila.rs`; nesta pasta `CRITERIO.md`, `CRITERIO-ANTES-DA-CALIBRACAO.sha256`, `CONGELADO.sha256`, `janela-g4d2.sh`, `REF.sha256`, `DUMP.sha256`, `agrega-calib.py`, `calib-bruta/`, `calib-g4d2-p1p2.tsv`, `RESUMO-CALIBRACAO.md`. Referências CPU (fora do repositório): `~/.cache/lastro-testes/g4d2-ref`, 9 arquivos.
