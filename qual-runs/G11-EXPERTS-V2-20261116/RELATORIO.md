# G11: gemv dos experts roteados v2 na RTX 5090, relatório

Uma janela (roteiro 08:01:52 a 08:01:57, 5 s; a pasta de resultado leva o carimbo 08:01:27), critério `CRITERIO.md` 3d8e0770…, commit f6c2d8f, revisões 258 e 259 (APPROVE x2 na 259). Janela VALIDA (rc=0, validade coerente). Strata religado (active). Resultado em `resultado-20261116-080127/`. Medida do kernel isolado.

Decisão da regra congelada (analisador): **ESCOLHA ea: SUCESSO** (R_b = 0,542 <= 0,65, nenhuma matriz mais de 5% mais lenta, equivalência ok). eb e ec: NAO MELHORA, porque `expert_down` fica mais de 5% mais lento (eb 0,65x, ec 0,87x).

Cadeia de 8 experts como o motor chama (5 lançamentos por expert, um sync por lançamento), us por token por camada:

| candidato | atual | candidato | razão R_b | x40 camadas (informativo) |
|---|---|---|---|---|
| ea (v2a, BM 8 U 8) | 578,0 | 313,5 | 0,542 | 23,12 para 12,54 ms/passo |
| eb | 578,0 | 326,2 | 0,564 | 23,12 para 13,05 |
| ec | 578,0 | 308,7 | 0,534 | 23,12 para 12,35 |

Por matriz (ea): gate e up 20,21 para 3,59 us (5,6x); down 3,30 para 3,23 us (1,02x). O ec é o mais rápido na cadeia e em gate/up (2,87 us, 7,0x), mas perde por S2 no down (3,79 contra 3,30 us, 15% mais lento); a regra descarta, como congelado. Leitura encadeada sem sync (a): 371 para 105 us por token por camada (0,28).

Leitura: a cadeia ainda custa 313 us por camada com ea, bem acima dos 105 us da leitura encadeada: o que resta é o custo do sync por lançamento e dos lançamentos elementwise (silu_mul, acc), que a unidade não toca. Se o ganho se mantiver no motor, `experts.kernel` cai de ~23 para ~12,5 ms no passo (39,5 para ~29 ms), e o próximo bloco passa a ser lançamento e espera (A).

O que NÃO se conclui: o ganho no motor completo (só kernel isolado; a integração é a G12); a equivalência numérica de ponta a ponta com o v2a nos experts (a regra mede por matriz dentro de D); o efeito no prefill; agrupar os 8 experts numa grade só (exige mudar chamada e buffers: fica para decisão do Breno, descrito no PLANO §3).
