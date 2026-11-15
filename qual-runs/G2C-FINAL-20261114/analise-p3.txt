# Analise G2 (F32 contra llama.cpp)

Constantes: atol=1e-06 k=1 k2=2; fator da margem=2; ruido abs dos logits=0.620214

| camada | L2 rel (max sobre passos) | passo do pico | abs max | limite | razao L2/limite | veredito |
|---|---|---|---|---|---|---|
| 0 | 1.4543e-02 | 0 | 6.641e-03 | 6.6585e-02 | 0.218 | PASSA |
| 1 | 1.5846e-02 | 0 | 1.432e-02 | 6.2209e-02 | 0.255 | PASSA |
| 2 | 2.4337e-02 | 3 | 2.128e-02 | 5.5678e-02 | 0.437 | PASSA |
| 3 | 5.3475e-02 | 2 | 2.407e-02 | 8.0744e-02 | 0.662 | PASSA |
| 4 | 5.1872e-02 | 2 | 3.144e-02 | 1.2394e-01 | 0.419 | PASSA |
| 5 | 7.7863e-02 | 4 | 5.244e-02 | 1.1689e-01 | 0.666 | PASSA |
| 6 | 7.2336e-02 | 4 | 1.122e-01 | 9.4146e-02 | 0.768 | PASSA |
| 7 | 9.5960e-02 | 4 | 7.512e-02 | 1.2398e-01 | 0.774 | PASSA |
| 8 | 9.7972e-02 | 4 | 9.172e-02 | 1.1569e-01 | 0.847 | PASSA |
| 9 | 9.0964e-02 | 4 | 7.832e-02 | 1.1929e-01 | 0.763 | PASSA |
| 10 | 7.0697e-02 | 4 | 1.579e-01 | 1.0728e-01 | 0.659 | PASSA |
| 11 | 9.6396e-02 | 2 | 1.598e-01 | 1.1004e-01 | 0.876 | PASSA |
| 12 | 1.0244e-01 | 2 | 1.725e-01 | 1.5333e-01 | 0.668 | PASSA |
| 13 | 1.2755e-01 | 2 | 1.706e-01 | 1.4655e-01 | 0.870 | PASSA |
| 14 | 1.0676e-01 | 2 | 4.321e-01 | 1.3527e-01 | 0.789 | PASSA |
| 15 | 1.2370e-01 | 2 | 2.141e-01 | 1.5456e-01 | 0.800 | PASSA |
| 16 | 1.4159e-01 | 2 | 2.602e-01 | 1.5066e-01 | 0.940 | PASSA |
| 17 | 1.4917e-01 | 2 | 4.137e-01 | 2.0686e-01 | 0.721 | PASSA |
| 18 | 1.3774e-01 | 2 | 2.984e-01 | 2.1129e-01 | 0.652 | PASSA |
| 19 | 1.6313e-01 | 2 | 3.209e-01 | 2.3007e-01 | 0.709 | PASSA |
| 20 | 1.8285e-01 | 2 | 5.498e-01 | 2.5087e-01 | 0.729 | PASSA |
| 21 | 1.8105e-01 | 2 | 2.782e+00 | 2.4665e-01 | 0.734 | PASSA |
| 22 | 1.3992e-01 | 2 | 9.093e+00 | 2.3713e-01 | 0.590 | PASSA |
| 23 | 1.6399e-01 | 2 | 8.098e+00 | 2.3656e-01 | 0.693 | PASSA |
| 24 | 1.6407e-01 | 2 | 7.865e+00 | 2.3551e-01 | 0.697 | PASSA |
| 25 | 1.7339e-01 | 2 | 7.772e+00 | 2.4733e-01 | 0.701 | PASSA |
| 26 | 1.3674e-01 | 2 | 8.049e+00 | 2.4444e-01 | 0.559 | PASSA |
| 27 | 1.3668e-01 | 2 | 7.486e+00 | 2.4891e-01 | 0.549 | PASSA |
| 28 | 1.4191e-01 | 2 | 6.599e+00 | 2.2121e-01 | 0.642 | PASSA |
| 29 | 1.4325e-01 | 2 | 5.892e+00 | 2.1065e-01 | 0.680 | PASSA |
| 30 | 1.2828e-01 | 2 | 7.118e+00 | 2.0075e-01 | 0.639 | PASSA |
| 31 | 1.4007e-01 | 2 | 4.555e+00 | 2.2246e-01 | 0.630 | PASSA |
| 32 | 1.3303e-01 | 2 | 3.830e+00 | 2.4721e-01 | 0.538 | PASSA |
| 33 | 1.1422e-01 | 2 | 3.700e+00 | 2.6478e-01 | 0.431 | PASSA |
| 34 | 9.6826e-02 | 2 | 9.213e+00 | 2.5368e-01 | 0.382 | PASSA |
| 35 | 9.9005e-02 | 0 | 3.664e+00 | 2.7518e-01 | 0.360 | PASSA |
| 36 | 1.0352e-01 | 2 | 3.224e+00 | 2.6524e-01 | 0.390 | PASSA |
| 37 | 1.2452e-01 | 3 | 2.641e+00 | 2.5412e-01 | 0.490 | PASSA |
| 38 | 1.1608e-01 | 3 | 2.611e+00 | 2.1772e-01 | 0.533 | PASSA |
| 39 | 9.4366e-02 | 2 | 4.925e-01 | 2.4567e-01 | 0.384 | PASSA |

| passo | logits L2 rel | abs max | argmax ref | argmax motor | margem ref | margem motor | argmax |
|---|---|---|---|---|---|---|---|
| 0 | 3.6718e-02 | 1.236e+00 | 735 | 735 | 3.4162 | 3.4528 | igual |
| 1 | 4.9482e-02 | 7.990e-01 | 1586 | 1586 | 3.0741 | 3.1739 | igual |
| 2 | 7.8454e-02 | 1.333e+00 | 735 | 735 | 4.1441 | 3.8452 | igual |
| 3 | 7.6725e-02 | 1.947e+00 | 224094 | 224094 | 2.1364 | 2.0375 | igual |
| 4 | 5.1791e-02 | 6.536e-01 | 735 | 735 | 4.5169 | 4.6746 | igual |

Roteamento (informativo no F32; estrito no emulado): 26265 de 86624 tokens-camada com top-8 diferente.
Tempo: 0.108 s por token.
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 26, faixa [1024,2048): maximo por token 0.6803 > k2 x l2_rel_token_max 0.5896
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 27, faixa [1024,2048): maximo por token 0.6696 > k2 x l2_rel_token_max 0.5372
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 28, faixa [1024,2048): maximo por token 0.7111 > k2 x l2_rel_token_max 0.534
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 29, faixa [1024,2048): maximo por token 0.7341 > k2 x l2_rel_token_max 0.5066
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 30, faixa [1024,2048): maximo por token 0.8198 > k2 x l2_rel_token_max 0.4636
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 31, faixa [1024,2048): maximo por token 0.6935 > k2 x l2_rel_token_max 0.4688
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 32, faixa [1024,2048): maximo por token 0.7177 > k2 x l2_rel_token_max 0.4375
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 33, faixa [1024,2048): maximo por token 0.6514 > k2 x l2_rel_token_max 0.3871
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 34, faixa [1024,2048): maximo por token 0.7305 > k2 x l2_rel_token_max 0.3423
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 35, faixa [1024,2048): maximo por token 0.742 > k2 x l2_rel_token_max 0.4085
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 36, faixa [1024,2048): maximo por token 0.7399 > k2 x l2_rel_token_max 0.3904
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 37, faixa [1024,2048): maximo por token 0.6531 > k2 x l2_rel_token_max 0.4063
ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): camada 38, faixa [1024,2048): maximo por token 0.5647 > k2 x l2_rel_token_max 0.3404

VEREDITO: PASSA
