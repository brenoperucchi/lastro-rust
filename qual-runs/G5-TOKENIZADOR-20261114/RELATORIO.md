# G5: tokenizador do Groot lido do GGUF (14/11/2026)

## Resultado

Escopo: o G5 do plano lista "template"; esta entrega cobre o vocabulário, as fusões, os tokens especiais, a pré-tokenização e a LEITURA do texto do chat template, mas NÃO renderiza mensagens com ele. A renderização (interpretador Jinja ou renderização fixa do template do Qwen3.5, com `POST /apply-template` do `llama-server` como oráculo) fica proposta como unidade própria G5b; dividir o G5 muda o plano e depende de aval do coordenador/Breno, então o plano não foi editado.

Tokenizador BPE em Rust, vocabulário e fusões lidos do próprio GGUF, igual ao `llama-tokenize` do build de referência de CPU em todos
os casos medidos. Divergências medidas: **0** em 57 casos do corpus, 400 casos diferenciais ao vivo e 6 conferências dos prompts p1/p2/p3.

## Arquivos

- `rust/moe-rt/src/tokenizador/groot.rs` (novo): `TokenizadorGguf`, `pre_tokeniza_qwen35`, leitura dos arrays grandes do cabeçalho.
- `rust/moe-rt/src/tokenizador/tabelas_llamacpp.rs` (gerado): classes `\p{L}`, `\p{M}`, `\p{N}`, `\s` do próprio llama.cpp.
- `rust/moe-rt/src/tokenizador.rs`: só duas linhas (`mod tabelas_llamacpp;` e `pub mod groot;`). O tokenizador do Granite não mudou.
- `rust/moe-rt/tests/tokenizador_groot.rs`: 9 testes.
- `qual-runs/G5-TOKENIZADOR-20261114/`: `corpus/` (19 arquivos, 2498 bytes), `gera-fixtures.sh`, `gera_tabelas_llamacpp.py`,
  `fixtures/ids-llamacpp.tsv` (57 linhas, 17 KB, 17049 bytes), este relatório.

## Reaproveitamento do que já existia

O módulo do Granite (`tokenizador.rs`) lê um `tokenizer.json` do HF, só cobre o BPE ByteLevel com a regex do GPT-2 e usa tabelas
`\p{L}`/`\p{N}` do HF. O Groot usa outro pré-tokenizador (`qwen35`), outro Unicode e metadados do GGUF, então a lógica não serve. Foi
reaproveitado só `bytes_para_chars` (mapa de bytes do GPT-2) e `ErroTokenizador`. Nada foi duplicado além do que a diferença exige.

## Metadados do Groot (lidos do arquivo)

`tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen35`, 248320 tokens, 247587 fusões, bos 248044, eos 248046, padding 248044,
`add_bos_token = false`, `add_eos_token = false`, `normalizer.nfc = true`, chat template com texto Jinja guardado (acessor
`chat_template()`). 33 tokens especiais (CONTROL, USER_DEFINED ou UNKNOWN).

## Pré-tokenizador qwen35: o que cobre

O `llama-vocab.cpp` declara a regex `(?:'[sS]|...)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
mas o código que a executa é `unicode_regex_split_custom_qwen35` em `unicode.cpp` (função à mão, não regex). A porta segue essa função
linha a linha, inclusive os casos de borda dela (espaço final sozinho vira um pedaço, `\s+(?!\S)` deixa o último espaço para a palavra
seguinte). As classes Unicode vêm de `unicode-data.cpp` do llama.cpp (136726 pontos L, 2450 M, 1831 N, 25 de espaço), não do `std` do
Rust nem do HF. A tabela é regenerável com `gera_tabelas_llamacpp.py` (sha256 da fonte no cabeçalho do `.rs`).

Convenção de BOS: `llama-tokenize` só põe BOS se o modelo pedir (`add_bos_token`); o Groot não pede, então `padrao` e `--no-bos` dão ids
idênticos (a fixture prova isso nos 19 arquivos). Não existe variante "com BOS" na ferramenta; a API faz `codifica(texto, add_especiais,
parse_especiais)` e `add_especiais` só tem efeito se o arquivo mandar. Tokens especiais escritos no texto: `llama-tokenize` os reconhece
por padrão (`parse_special` ligado); o `g1-dump` usou `parse_special = false` e `add_special = add_bos` (falso), com o prompt via
`-p "$(cat arquivo)"` (apaga as quebras finais). Os testes cobrem as duas opções.

## Testes (resultado literal, última execução)

```
running 9 tests
test bos_explicito_e_opcoes ... ok
test cada_especial_vira_um_unico_id ... ok
test corpus_bate_com_llama_tokenize ... ok
test diferencial_ao_vivo ... ok
test fixtures_bem_formadas_e_coerentes ... ok
test ida_e_volta_e_decodificacao ... ok
test metadados_do_groot ... ok
test pre_tokenizador_cobre_o_corpus_sem_modelo ... ok
test prompts_do_g1_dao_os_mesmos_ids ... ok
test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 78.03s
```

Contagens: corpus 57 casos (19 arquivos x 3 variantes), 0 divergências; diferencial ao vivo 400 casos (200 textos pseudoaleatórios de semente
fixa x 2 opções de especiais), 0 divergências; 33 tokens especiais cada um virando um único id; p1/p2/p3: ids iguais a
`G1-REFERENCIA-20261114/resultados/ids-p*.txt` e a `g1-p*/ids.txt` do cache local (6 conferências), e decode(encode(prompt)) == prompt.
`cargo test --release --lib tokenizador`: 12 testes ok (9 do Granite já existentes + 3 novos do pré-tokenizador).
Sem `GROOT_GGUF` os testes com modelo se declaram ignorados e passam; com `LASTRO_EXIGE_MODELOS=1` falham (conferido).
Prova de que a suíte pega erro: trocando `n_esp > 1` por `n_esp > 2` no `\s+(?!\S)`, o teste do corpus falhou com 12 divergências (revertido).

## Hashes

- llama-tokenize: 291bbf54f2eaa3ce0483da417aee2b2adabc0fa79576a1d46ef0f502b52b9938 (llama.cpp 0893ec98f5eafad36a43a72cd1c3723d72b0d03a)
- modelo Q8_0: 20230129536 bytes, sha256 7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
- ids-llamacpp.tsv: 25bc358a19633041623ab1a3a2e9a58cb0442270ab538e7030e8be1b2b7634cb
- corpus (sha256 da lista de sha256 em ordem): c63dce95549096651ca662376569ffb135a8f9f3781008bb279f8dea7474f21d
- gera-fixtures.sh: ae959cb1a521b3f793e1c60f0bed3b2c2e3f68aeecac70c1a40824df9271f123
- gera_tabelas_llamacpp.py: 04368b8124531b5ebd0504af0abc413a6ffda33255b7ba68f0085d07ed348bf8
- groot.rs: 2ec7ec21124fbf7aa305e5d8411ea2ed8ea9196c56c82ae493b0247ccc37dfec
- tabelas_llamacpp.rs: bbd52964f0f7069be9aaa3df40b19a36d6c65a5d306ff681c6dab50ad926d5fb
- tokenizador_groot.rs: 1756adfd3614403900b7ebf723e8f4e54108f840dc267fe9af3c0c030233b2d0

## Como rodar os testes
`cd rust/moe-rt && . <env-g1.sh> && LASTRO_EXIGE_MODELOS=1 CUDA_VISIBLE_DEVICES= cargo test --release --test tokenizador_groot -- --test-threads=1` (precisa de `GROOT_GGUF` e do `llama-tokenize` em `LLAMA` ou `LASTRO_REF_BUILD`; cerca de 80 s).

## Como regenerar

```
LLAMA=<pasta bin do build de referência> GROOT_GGUF=<groot.gguf> qual-runs/G5-TOKENIZADOR-20261114/gera-fixtures.sh
LLAMA_SRC=<árvore do llama.cpp> python3 -I qual-runs/G5-TOKENIZADOR-20261114/gera_tabelas_llamacpp.py rust/moe-rt/src/tokenizador/tabelas_llamacpp.rs
```

## Diferenças conhecidas e o que ficou sem fazer

- NFC: o GGUF declara `normalizer.nfc = true`, mas neste llama.cpp só o tokenizador UGM aplica NFC; o BPE não. Esta implementação segue o
  llama.cpp (sem NFC). Um texto com acento decomposto (e + U+0301) pode dar ids diferentes dos do `tokenizer.json` do HF; o corpus tem
  `11-nfd.txt` e bate com o llama.cpp. Se o alvo passar a ser o HF, falta implementar NFC (precisa das tabelas de decomposição/composição).
- Chat template: só o texto Jinja é guardado. Falta um interpretador de Jinja (ou uma renderização fixa do template do Qwen3.5, com
  `<think>`, ferramentas, imagens) para aplicar às mensagens.
- Entrada com UTF-8 inválido: a API recebe `&str`, o chamador não consegue passar; o llama.cpp lança exceção.
- Decodificação não tem ferramenta de referência (o `llama-tokenize` não detokeniza); foi conferida por ida e volta exata em bytes no corpus
  e nos prompts, não contra o llama.cpp.
- `lstrip`/`rstrip` de especiais, vocabulários com `pre` diferente de `qwen35` e arquivos em partes (só o primeiro arquivo é lido, e o
  `Gguf::abrir` precisa que os tensores dele sejam válidos) ficaram de fora. O desempate entre especiais de mesmo tamanho é por id
  (o llama.cpp usa `std::sort`, instável); não afeta o Groot.
- Velocidade: carregar o vocabulário (header de ~25 MB) e o BPE usam `HashMap<Vec<u8>, _>`; sem medida de desempenho nesta entrega.
