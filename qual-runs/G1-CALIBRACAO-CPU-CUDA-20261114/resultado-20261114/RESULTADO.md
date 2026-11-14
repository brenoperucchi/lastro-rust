# Resultado da calibracao (i): CPU x CUDA parcial

Pares analisados: ngl0-p1 (primeira camada na GPU: 99), ngl16-p1 (primeira camada na GPU: 26), ngl16-p2 (primeira camada na GPU: 26), ngl16-p1-rep (primeira camada na GPU: 26)
Ruido oficial (maximo sobre): ngl16-p1, ngl16-p2

## REPROVA
- CPU-NAO-IDENTICO ngl16-p1 s0-l_out-25 (camada de CPU diferente da referencia CPU)
- CPU-NAO-IDENTICO ngl16-p2 s0-l_out-25 (camada de CPU diferente da referencia CPU)
- CPU-NAO-IDENTICO ngl16-p2 s2-l_out-25 (camada de CPU diferente da referencia CPU)
- CPU-NAO-IDENTICO ngl16-p2 s4-l_out-25 (camada de CPU diferente da referencia CPU)
- CPU-NAO-IDENTICO ngl16-p1-rep s0-l_out-25 (camada de CPU diferente da referencia CPU)

## Determinismo (mesma configuracao CUDA duas vezes)
- ngl16-p1-vs-rep: IDENTICO bit a bit (4931 arquivos)

## Ruido(i) global (camadas na GPU, max sobre passos e tokens; l_out)
- abs_max: 0.204185486 ngl16-p2 s0-l_out-34 0
- rel_ref: 0.0478680168 ngl16-p2 s4-l_out-36 4
- l2_rel: 0.0529193068 ngl16-p2 s4-l_out-39 4
- l2_rel_token_max: 0.0970760377 ngl16-p2 s0-l_out-35 0

## Ruido(i) dos logits (max sobre passos)
- abs_max: 0.620213509 ngl16-p2 s4-result_output
- rel_ref: 0.0241591851 ngl16-p2 s1-result_output
- l2_rel: 0.0350756895 ngl16-p2 s1-result_output
- l2_rel_token_max: 0.0350756895 ngl16-p2 s1-result_output

## Ruido(i) por camada (l_out; max sobre passos e tokens dos pares oficiais)

| camada | abs_max | rel_ref | l2_rel | l2_rel_token_max | pico em (par, passo) |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 1 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 2 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 3 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 4 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 5 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 6 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 7 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 8 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 9 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 10 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 11 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 12 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 13 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 14 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 15 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 16 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 17 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 18 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 19 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 20 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 21 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 22 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 23 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 24 | 0 | 0 | 0 | 0 | ngl16-p1 0 |
| 25 | 1.1920929e-07 | 4.48460458e-08 | 2.05996657e-08 | 3.5478058e-08 | ngl16-p1 0 |
| 26 | 0.0052986145 | 0.0008870297 | 0.00208436973 | 0.00238872482 | ngl16-p2 0 |
| 27 | 0.0152146034 | 0.00227697416 | 0.00538897239 | 0.0439664145 | ngl16-p2 0 |
| 28 | 0.0152421482 | 0.00471000894 | 0.0069876281 | 0.0388304062 | ngl16-p2 0 |
| 29 | 0.0239620507 | 0.00525001985 | 0.010669446 | 0.0453267068 | ngl16-p2 0 |
| 30 | 0.0194121599 | 0.0105101486 | 0.0115615058 | 0.0549734307 | ngl16-p2 0 |
| 31 | 0.0350387096 | 0.0122508063 | 0.0184953112 | 0.070359816 | ngl16-p2 0 |
| 32 | 0.040661335 | 0.0136885939 | 0.0480343225 | 0.0592609014 | ngl16-p2 0 |
| 33 | 0.0673279501 | 0.0190671055 | 0.0443271473 | 0.0952553548 | ngl16-p2 0 |
| 34 | 0.204185486 | 0.0372288479 | 0.0451811773 | 0.0674869207 | ngl16-p2 0 |
| 35 | 0.0985629559 | 0.0349628553 | 0.0496421251 | 0.0970760377 | ngl16-p1 0 |
| 36 | 0.103229284 | 0.0478680168 | 0.0480352745 | 0.0911523477 | ngl16-p1 0 |
| 37 | 0.0948705673 | 0.0261756333 | 0.0475561721 | 0.0833915244 | ngl16-p2 0 |
| 38 | 0.158227921 | 0.0118867115 | 0.0445778296 | 0.0740555889 | ngl16-p2 1 |
| 39 | 0.0928194523 | 0.0376999924 | 0.0529193068 | 0.0529193068 | ngl16-p1 3 |

## ngl0-p1: logits por passo

| passo | argmax ref | argmax cuda | margem ref | margem cuda | abs_max | rel_ref | l2_rel | divergencia explicada pelo erro dos logits |
|---|---|---|---|---|---|---|---|---|
| 0 | 11751 | 11751 | 0.0423498154 | 0.0423498154 | 0 | 0 | 0 | n/a (igual) |
| 1 | 13 | 13 | 0.0607194901 | 0.0607194901 | 0 | 0 | 0 | n/a (igual) |
| 2 | 198 | 198 | 0.863302231 | 0.863302231 | 0 | 0 | 0 | n/a (igual) |
| 3 | 32 | 32 | 1.62119102 | 1.62119102 | 0 | 0 | 0 | n/a (igual) |
| 4 | 6511 | 6511 | 1.31316376 | 1.31316376 | 0 | 0 | 0 | n/a (igual) |

## ngl0-p1: roteamento (top-8 por camada, passo e token)

- pares (camada,token) comparados: 356; conjunto diferente: 0 (quase-empate: 0, divergencia larga: 0); so a ordem diferente: 0
- erro maximo dos pesos normalizados nos experts comuns: abs 0, relativo 0

## ngl16-p1: logits por passo

| passo | argmax ref | argmax cuda | margem ref | margem cuda | abs_max | rel_ref | l2_rel | divergencia explicada pelo erro dos logits |
|---|---|---|---|---|---|---|---|---|
| 0 | 11751 | 11751 | 0.0423498154 | 0.159331322 | 0.174315453 | 0.012123967 | 0.0181420516 | n/a (igual) |
| 1 | 13 | 13 | 0.0607194901 | 0.056427002 | 0.16866231 | 0.0105118685 | 0.0160436821 | n/a (igual) |
| 2 | 198 | 198 | 0.863302231 | 0.88197422 | 0.18106389 | 0.0127895658 | 0.0108789929 | n/a (igual) |
| 3 | 32 | 32 | 1.62119102 | 1.63891411 | 0.147091389 | 0.010149737 | 0.00967787589 | n/a (igual) |
| 4 | 6511 | 6511 | 1.31316376 | 1.32647896 | 0.233644247 | 0.0168858238 | 0.0206681875 | n/a (igual) |

## ngl16-p1: roteamento (top-8 por camada, passo e token)

- pares (camada,token) comparados: 356; conjunto diferente: 4 (quase-empate: 3, divergencia larga: 1); so a ordem diferente: 21
- erro maximo dos pesos normalizados nos experts comuns: abs 0.00812637806, relativo 0.0487735843
- camada 32 passo 0: 1 de 5 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 34 passo 0: 1 de 5 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 35 passo 0: 1 de 5 tokens com conjunto diferente (quase-empate 0, larga 1)
- camada 32 passo 4: 1 de 1 tokens com conjunto diferente (quase-empate 1, larga 0)

## ngl16-p2: logits por passo

| passo | argmax ref | argmax cuda | margem ref | margem cuda | abs_max | rel_ref | l2_rel | divergencia explicada pelo erro dos logits |
|---|---|---|---|---|---|---|---|---|
| 0 | 271 | 271 | 4.4946146 | 4.54213142 | 0.203860283 | 0.0121303793 | 0.0122895407 | n/a (igual) |
| 1 | 248068 | 248068 | 8.60882473 | 8.74448967 | 0.554884672 | 0.0241591851 | 0.0350756895 | n/a (igual) |
| 2 | 198 | 198 | 10.6595163 | 10.6559811 | 0.360356331 | 0.0154712047 | 0.0117056451 | n/a (igual) |
| 3 | 90700 | 90700 | 2.19524574 | 2.20389557 | 0.251583219 | 0.0112441939 | 0.0193072039 | n/a (igual) |
| 4 | 8340 | 8340 | 9.79149818 | 9.70088577 | 0.620213509 | 0.0237928392 | 0.0312830562 | n/a (igual) |

## ngl16-p2: roteamento (top-8 por camada, passo e token)

- pares (camada,token) comparados: 2228; conjunto diferente: 51 (quase-empate: 51, divergencia larga: 0); so a ordem diferente: 104
- erro maximo dos pesos normalizados nos experts comuns: abs 0.0178517699, relativo 0.0774165508
- camada 27 passo 0: 2 de 53 tokens com conjunto diferente (quase-empate 2, larga 0)
- camada 28 passo 0: 1 de 53 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 29 passo 0: 1 de 53 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 30 passo 0: 2 de 53 tokens com conjunto diferente (quase-empate 2, larga 0)
- camada 31 passo 0: 5 de 53 tokens com conjunto diferente (quase-empate 5, larga 0)
- camada 32 passo 0: 3 de 53 tokens com conjunto diferente (quase-empate 3, larga 0)
- camada 33 passo 0: 3 de 53 tokens com conjunto diferente (quase-empate 3, larga 0)
- camada 34 passo 0: 6 de 53 tokens com conjunto diferente (quase-empate 6, larga 0)
- camada 35 passo 0: 5 de 53 tokens com conjunto diferente (quase-empate 5, larga 0)
- camada 36 passo 0: 5 de 53 tokens com conjunto diferente (quase-empate 5, larga 0)
- camada 37 passo 0: 4 de 53 tokens com conjunto diferente (quase-empate 4, larga 0)
- camada 38 passo 0: 11 de 53 tokens com conjunto diferente (quase-empate 11, larga 0)
- camada 37 passo 1: 1 de 1 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 38 passo 1: 1 de 1 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 33 passo 4: 1 de 1 tokens com conjunto diferente (quase-empate 1, larga 0)

## ngl16-p1-rep: logits por passo

| passo | argmax ref | argmax cuda | margem ref | margem cuda | abs_max | rel_ref | l2_rel | divergencia explicada pelo erro dos logits |
|---|---|---|---|---|---|---|---|---|
| 0 | 11751 | 11751 | 0.0423498154 | 0.159331322 | 0.174315453 | 0.012123967 | 0.0181420516 | n/a (igual) |
| 1 | 13 | 13 | 0.0607194901 | 0.056427002 | 0.16866231 | 0.0105118685 | 0.0160436821 | n/a (igual) |
| 2 | 198 | 198 | 0.863302231 | 0.88197422 | 0.18106389 | 0.0127895658 | 0.0108789929 | n/a (igual) |
| 3 | 32 | 32 | 1.62119102 | 1.63891411 | 0.147091389 | 0.010149737 | 0.00967787589 | n/a (igual) |
| 4 | 6511 | 6511 | 1.31316376 | 1.32647896 | 0.233644247 | 0.0168858238 | 0.0206681875 | n/a (igual) |

## ngl16-p1-rep: roteamento (top-8 por camada, passo e token)

- pares (camada,token) comparados: 356; conjunto diferente: 4 (quase-empate: 3, divergencia larga: 1); so a ordem diferente: 21
- erro maximo dos pesos normalizados nos experts comuns: abs 0.00812637806, relativo 0.0487735843
- camada 32 passo 0: 1 de 5 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 34 passo 0: 1 de 5 tokens com conjunto diferente (quase-empate 1, larga 0)
- camada 35 passo 0: 1 de 5 tokens com conjunto diferente (quase-empate 0, larga 1)
- camada 32 passo 4: 1 de 1 tokens com conjunto diferente (quase-empate 1, larga 0)

## Veredito da analise: REPROVA

