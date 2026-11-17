# Unidade B: cópia de experts do cache em paralelo (resultado)

Janela única na RTX 5090, 17/11/2026, 19:52 a 20:03 (rc=0). Critério congelado antes dos dados (CRITERIO.md sha256 66b75176ba5abf2a88876a7794c72444c6ea8214f0ad0d758492588b9b8be9e1), commit 3a856db, revisões 274 a 279 e consultas do scout 10 e 11. Pasta do resultado: `resultado-20261117-195203/` (veredito em `veredito-b.txt`, validade VALIDA).

## Decisão: SUCESSO

`LASTRO_CACHE=paralelo` (3 fios, padrão segue `ref`) contra `ref`, mesmas saídas:

| Medida | Resultado | Meta |
|---|---|---|
| G1 (cache_pedir) por token, p2 | 34,285 -> 22,287 ms (0,650) | <= 0,75 |
| G1 por token, p4 | 36,710 -> 23,673 ms (0,645) | <= 0,75 |
| G1 por token, p3 | 38,057 -> 24,513 ms (0,644) | <= 0,75 |
| memcpy por token (p2 / p4 / p3) | 31,4 -> 14,7 / 33,8 -> 15,6 / 35,1 -> 16,2 ms | |
| Prefill (tok/s, só prefill_resto), p2+p4 | 1,225x | >= 1,10x |
| Prefill, p3 | 1,315x | >= 1,10x |
| Decode (ms/passo, média dos 3 prompts) | 18,865 -> 18,903 (0,998x) | >= 0,95x |
| Pico de VRAM | 12.257.067.008 B (11,41 GiB) | <= 12 GiB |

Corretude (C1 a C4) ok; ids e logits iguais ao `ref` nos 10 pedidos `paralelo` (igualdade bit a bit relatada). As contagens que a unidade promete iguais (bytes, cópias, acertos, faltas, operações memcpy/h2d/pedir) são idênticas entre as vias. Prova de caminho: pedaços divididos entre os fios só em `paralelo`.

## Observações

- O ganho vem do `memcpy` de uma thread só (87 a 91% de G1 na G14), que caiu a cerca de metade.
- O `sync` por token sobe (2,1 -> 5,8 a 6,1 ms): é a espera pelos trabalhadores, já dentro de G1; o saldo de G1 continua em 0,64 a 0,65.
- Decode não muda (o decode quase não passa pelo cache de cópia).
- O ganho do prefill é o que a G14 permitia esperar do corte de G1; o risco de medida registrado no critério (latência de acordar o pool) não derrubou a meta.

## Pendências (não decididas aqui)

- Troca do padrão para `LASTRO_CACHE=paralelo` e seu escopo: decisão do Breno (mesmo critério do `LASTRO_RASCUNHO=fixo`).
- Re-perfil com `fixo` + `paralelo` juntos para ver o que sobra do prefill e do decode.
- `cuMemHostRegister` do mmap segue como candidato futuro (não testado).
- Achados P3 do scout/rev-2 sobre `/tmp` na unidade A (test-janela-a.sh, mutantes-a.sh) ficam registrados; arquivos congelados da A não foram tocados.

## Preparação (resumo)

Seis rodadas de nível 2: rev-2 APPROVE em todas; rev-1 parcial nas três primeiras e depois achados reais (bytes nas contagens, domínio das células, campo ausente, validade ilegível), todos corrigidos. Bateria final sem GPU: autoteste ok, 124 de 124 mutantes de script, 15 de 15 de Rust.
