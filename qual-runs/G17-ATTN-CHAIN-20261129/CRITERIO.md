# G17 atenção encadeada: critério congelado antes de qualquer pedido

Unidade `G17-ATTN-CHAIN-20261129`. Decide se a atenção encadeada por inteiro (chave nova `LASTRO_ATTN_CHAIN`) é adotável, por A/B de ponta a ponta medindo SÓ ms por passo de decode, com o mesmo protocolo e o mesmo aparato da `G16-S3-FUSAO-20261128` (harness, janela, lançador e analisador adaptados; nenhuma instrumentação nova). Os hashes deste arquivo e do analisador são capturados pelo roteiro da janela ANTES do primeiro pedido e gravados no arquivo de validade; nenhum número deste critério muda depois de ver dado.

## 1. Variantes e roteiro

- **A**: `LASTRO_ENCADEIA=on`, `LASTRO_ATTN_CHAIN=off` (a atenção atual: norma e projeções q/k/v esperando a stream, q/k/v e `att_porta` descendo ao host e subindo de novo; 24 esperas por camada de atenção). **B**: `LASTRO_ENCADEIA=on`, `LASTRO_ATTN_CHAIN=on` (a atenção inteira na stream com uma descida por camada, 4 esperas por camada de atenção, como a GDN; mesmos kernels e mesma ordem; as verificações de finitude de q, k, v e `att_porta` viram contadores no device lidos na mesma descida). **ref**: `LASTRO_ENCADEIA=ref`, só a referência bit a bit de cada prompt. `LASTRO_ENCADEIA` continua com padrão `ref` e `LASTRO_ATTN_CHAIN` com padrão `off`. Todas as outras chaves nos padrões vigentes (`LASTRO_RASCUNHO=fixo`, cópia paralela com 3 fios, gemv e experts em `v2a`, experts em `grade`, `LASTRO_S3_FUSE=off`), `LASTRO_PERFIL_SEG=off` e `LASTRO_EVENT_PROFILE=off`.
- Prompts p2 e p4; 64 passos de decode por pedido. Por prompt, 17 pedidos: `ref` (descartado), depois `A A B B` (aquecimento, descartados: 2 por variante) e 3 blocos palindrômicos `A B B A` (12 pedidos medidos, 6 por variante). Total 34 pedidos.
- **Pares**: em cada bloco `A B B A` os pares adjacentes são (1º A, 1º B) e (2º B, 2º A): 2 pares por bloco, 6 pares por prompt. `d = ms(B) − ms(A)` do par.
- **Métrica por pedido**: mediana dos ms de cada passo de decode (relógio de parede ao redor de cada `decode`).

## 2. Estatística (fixada)

Por prompt: `S` = média dos 6 `ms(A)` medidos; `d̄` = média dos 6 `d`; `s` = desvio amostral dos `d`; intervalo de 95% da média pareada = `d̄ ± 2,5706 · s/√6` (t de Student, 5 graus de liberdade, constante fixa); **ganho** = `−d̄ / S · 100` (em % do passo; positivo = B mais rápido). O intervalo EXCLUI zero a favor de B quando `d̄ + 2,5706 · s/√6 < 0`. **Ruído**: desvio amostral dos 6 `ms(A)` dividido pela média deles, em %.

## 3. Validade (qualquer falha = SEM PROVA)

1. rc do roteiro 0, sem rc 139 (SIGSEGV), `estado=VALIDA` no arquivo de validade e os hashes das tabelas e dos binários batendo com os da validade e com os do comprovante do preflight (`.preflight-ok`).
2. A tabela tem os 34 pedidos do roteiro, na ordem, com os números esperados por prompt e variante.
3. Saída BIT A BIT igual à do `ref` do mesmo prompt em TODO pedido (hash de todos os logits e ids), inclusive os descartados.
4. Caminho: `chain_layers` = 0 em `ref` e em A; em B, ao menos `64 · 10` camadas (todas as camadas de atenção de todos os passos de decode); as chaves efetivas por pedido são as da variante.
5. Ruído de A por prompt `<= 1,0%` do passo (o mesmo limite da G16-S3-FUSAO, fixado antes do dado).
6. Regra de VRAM do G4e obrigatória (`VRAM-VIOLACAO` torna a janela inválida).
7. Strata: o envelope o para e religa; o coordenador confere depois que voltou `active` e saudável e registra. O analisador não decide isso.

## 4. Decisão (só com validade; sobre os DOIS prompts)

- **ADOTAVEL**: ganho `>= 1,0%` em AMBOS os prompts, o intervalo de 95% excluindo zero em ambos e a saída bit a bit igual ao `ref` (item 3.3).
- **NENHUM**: qualquer outro resultado válido (ganho abaixo de 1,0% em algum prompt, B mais lento, ou intervalo incluindo zero em algum prompt). A regra é parar e trazer o número ao coordenador; não há faixa intermediária nem nova rodada de instrumentação.

## 5. Classificação de falhas (herdada da G16-S3-FUSAO, sem mudança)

Valem para esta unidade, com os nomes trocados (`g16f` para `g17`, `G16F_*` para `G17_*`), as regras dos itens 6 e 7 do `CRITERIO.md` da `G16-S3-FUSAO-20261128` (erratas das rodadas 311 a 316): a etapa de segurança falhando ou não concluindo PARA a unidade (rc 4, sem linha `DECISAO:`); validade ausente ou incompleta PARA a unidade (rc 4); comprovante do preflight ausente PARA a unidade (rc 4), presente mas malformado ou divergente é SEM PROVA (rc 3); rc do envelope 5 ou 6 mantém a decisão com a linha `ATENCAO`, 4, 124, 130, 137 ou 143 são SEM PROVA, qualquer outro PARA a unidade; o rc 3 do envelope só é relay da janela com `rc=3` e o identificador desta execução na validade; o vigia da etapa e o sondador como lá. O `--pretest` (1 `ref` + 1 `B` do p2, 8 passos) só prova que o caminho roda; nunca é dado de decisão.

**Etapa de segurança desta unidade**: 9 testes de GPU do binário `encadeia_gpu` (filtro `gpu_encadeia_`): os 5 da G16-S3-FUSAO e os 4 da atenção encadeada (`gpu_encadeia_attn_chain_count_kernel_matches_the_cpu_mirror`, `gpu_encadeia_attn_chain_off_x_on_bit_a_bit`, `gpu_encadeia_attn_chain_nonfinite_is_detected_on_the_device_and_reset_recovers`, `gpu_encadeia_attn_chain_on_without_chained_launch_is_an_explicit_error`).

## 6. Limites do que o resultado diz

- O A/B dá o total (esperas removidas, cópias pelo host removidas, conferências no host trocadas por 4 kernels de um bloco e 4 cópias device a device a mais), não a causa.
- Só a RTX 5090, só p2 e p4, só decode de 1 token por vez; contexto longo (p3) e outra placa ficam de fora.
- O ponto onde um valor não finito é detectado muda: em B o núcleo da atenção já rodou com ele e a linha do cache K/V é zerada de novo antes do erro subir; o erro continua sendo do passo, com o mesmo rótulo (`q/k/v`, `att_porta`), e a camada exige `reset`. Isso é coberto pelos testes de GPU da etapa de segurança, não pela medida.
