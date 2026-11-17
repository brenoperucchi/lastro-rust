# G14: re-perfil com os padrões v2a/v2a/grade (17/11/2026)

Janela única na RTX 5090 (04:33 a 04:41, rc 0), envelope `janela-gpu-strata.sh`. Strata religado: active desde 04:41:36, NRestarts=0, GPU vazia antes de religar. Critério `CRITERIO.md` (eb2b284c) congelado antes dos dados, commit 0f5f1cf, revisões 268 a 270. Resultado: `resultado-20261117-043237/` (validade-g14.txt VALIDA, v2a/v2a/grade, p2/p4/p3 VALIDO; saída do analisador em `decisao-g14.txt`).

## Decisão pela regra congelada: A (lançamentos, esperas e cópias pequenas)

Decisão do decode, p2 e p4 juntos: A nos dois (B abaixo do piso de 1,15x: G1 de 0,2% do passo). R1 de 1,002 a 1,008, R2 de 6,9% a 7,0%, dispersão de parede 0,1% a 0,2%.

Decode (ms/passo): p2 18,75; p4 18,83; p3 19,25 (G13: 18,74; diferença 0,2% a 1,4%). Fatias do passo no decode de p2: G2 kernels 35,3% (estimado) a 47,2% (bruto); G3 lançamento/espera/cópias pequenas 55,3% a 43,4% (G3k 22,8%, G3o aloca/sobe/baixa/sync 32,5%); G1 0,2%; CPU marcada 2,3%; não atribuído 6,9%. Teto A (G3 a zero) 1,77x a 2,24x; teto B 1,002x. Cerca de 1.979 operações de GPU por token (972 kernels, 372 aloca, 262 sobe, 333 baixa, 40 sync).

Os maiores componentes do decode: experts.kernel 2,68 ms, gdn_proj 2,39, shared 1,88, gdn_nucleo 1,00, moe_soma aloca+baixa 1,60.

## Relato (não decide)

O prefill aponta outra letra: p2 B (G1 48,9% do passo, 17,9 ms/token), p3 B (G1 60,7%), p4 sem ordem. O prefill passa token a token pelo caminho do decode e mostra a cópia de experts (cache) dominando quando há troca de experts. A regra congelada decide só pelo decode; B fica como segunda frente, relevante para prompts longos.

## Próximo passo
A, com o candidato apontado nas revisões: buffer fixo da tabela de 192 bytes por camada no MoeRascunho (menos `sobe`), mais redução de `aloca`/`baixa`/`sync` do moe_soma e atn_nucleo (G3o 6,1 ms por token). Seguem as regras: critério congelado antes dos dados, revisão nível 2, teto de 12 GiB, sem push sem aval do Breno.

Não testado: nada fora das três tabelas; contadores conferidos pelo analisador (caminho v2a/v2a/grade presente nos três perfis).
