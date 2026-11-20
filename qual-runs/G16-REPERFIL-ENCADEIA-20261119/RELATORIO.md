# G16 re-perfil do decode com `LASTRO_ENCADEIA=on`: relatório da unidade (19/11/2026)

Estado: pronta para revisão. Nenhuma GPU foi usada e nenhum dado de GPU existe; a janela única depende de autorização do Breno. Nada foi commitado.

## O que foi feito

- Instrumentação mínima: `rust/moe-rt/src/perfil_seg.rs` (novo, chave `LASTRO_PERFIL_SEG` off/on, cronômetro de parede por segmento com `Instant` nas fronteiras que já esperam a stream) e 15 linhas de chamada em `modelo_gpu.rs`, `camada_gpu.rs` e `moe_gpu.rs`, cada uma numa linha própria `crate::perfil_seg::...;`. Tirando essas linhas, o código de produção dos três arquivos tem o hash FNV-1a do HEAD 485e2f0 (teste de fonte), logo lançamentos, ordem de redução, esperas e cópias não mudaram.
- Harness `rust/moe-rt/tests/g16p_integra.rs` (`gpu_g16p_integra`, `#[ignore]`): vias `ref`, `sem` (on, perfil off) e `com` (on, perfil on), 24 pedidos nos 4 prompts do G-1, três tabelas (resumo, passos, segmentos com 20 pares por pedido).
- `CRITERIO.md` (validade e regras do ranking e do alvo) e `analisa-g16p.py` (fail-closed, autoteste), congelados antes de qualquer dado (`CRITERIO-ANTES-DE-DADOS.sha256`).
- Roteiros `janela-g16p.sh`, `lanca-g16p.sh`, `compila-g16p.sh`, `test-janela-g16p.sh`, `mutantes-g16p.sh` e os dois `.env.exemplo`.

## Provas sem GPU (Debian, cópias de pasta real, jobs 4, TasksMax 300)

- `perfil_seg::tests`: 10 de 10. `encadeia::tests`: 22 de 22 (as marcas não quebraram os guardas existentes). `g16p_integra`: 20 anunciados, 17 passam, 3 de GPU ignorados.
- Suíte completa do moe-rt sem GPU (`--test-threads=4 --no-fail-fast`): só as 2 falhas conhecidas (`tokenizador::testes::prova_5a_ids_template_roundtrip_decode` e trybuild `protocolo_do_cache_recusado_pelo_compilador`). Com o paralelismo padrão da máquina (muitos núcleos) os testes `motor::` ficam instáveis (`stalled`); isso não depende desta unidade (o diretório `motor/` não mudou) e some com 4 threads.
- Autoteste do analisador: ok. Mutantes: 266 de 266 detectados em rodada única final (rc 0, 266 linhas `ok`, 56 min 57 s, 4 em paralelo, vigia e timeout de 4 h). A primeira rodada achou 2 não detectados: um mutante equivalente (`tabelas-sem-tabela-de-segmentos`, a contagem de linhas já recusa a falta do arquivo; removido) e a falta de teste de corrida no `resolve` (teste acrescentado em `perfil_seg.rs`).
- `test-janela-g16p.sh` com a compilação real do pacote em destino novo no Debian: rc 0, 159 linhas `ok`, nenhuma `FALHA`; o binário real lista 1 teste com o filtro exato do harness, 4 com `gpu_encadeia_` e 6 sem filtro.

## Riscos e o que não se conclui

- O cronômetro mede parede por trecho (GPU + espera + host), não tempo de GPU por kernel; trecho dominante misto pode exigir eventos CUDA numa unidade própria.
- A janela só vale se o overhead com/sem ficar <= 3% e a parcela não atribuída <= 15%; senão o resultado é SEM PROVA e o ranking não decide nada.
- Os testes de limites exatos (3,0%, 15%, 5,0%, 0,5 ponto) ficam em valores vizinhos por causa de ponto flutuante.
- Nenhuma conclusão de desempenho existe ainda.

## Correções da revisão 293

- P2: as decisões de fronteira (3,0%, 15%, 5,0%, 8%, 0,5 ponto) agora usam `Fraction` sobre os decimais persistidos e contagens inteiras; float só no relato. Testes novos exatamente na fronteira e de cada lado (10,1000 x 10,4030 VALIDA, 10,4031 SEM PROVA; 0,12 x 0,115 ALVO e 0,12 x 0,1151 EMPATE; 0,25 x 0,245 ALVO; 15% por soma exata em ns; dispersão 9,75 x 10,25 passa). Mutantes inclusivo e em-float repostos. Parágrafo novo no CRITERIO.md (aritmética exata; operadores inalterados).
- P3: controles preparo e morte do `mutantes-g16p.sh` usam `OVERHEAD_MAX = 0.03 `. Validados no Debian: preparo (`G16P_MUT_FORCA_FALHA_SUB`) falha dentro do worker, rc 1; morte (`G16P_MUT_FORCA_MORTE`) chega à execução e termina com "sem resultado", rc 1; texto recusa com "preparo da copia falhou", rc 1.
- Provas finais: autoteste ok; mutantes 274 de 274 em rodada única (rc 0, 57 min 18 s, 4 jobs); `test-janela-g16p.sh` com compilação real rc 0 (159 ok, 0 FALHA).
- Hashes: CONGELADO 5e65da22...c30cfb, CRITERIO-ANTES 6c48750b...90c7e0, CRITERIO.md 33b2a544...6e25, analisa-g16p.py 09ff6ba1...1fec1c43, mutantes-g16p.sh b2c2cb41...49b4c1 (valores completos no resumo da entrega).
