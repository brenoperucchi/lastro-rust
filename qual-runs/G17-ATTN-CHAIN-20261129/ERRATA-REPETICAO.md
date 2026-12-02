# Errata de 01/12/2026: uma repetição depois de SEM PROVA por ruído

Escrita depois da janela `resultado-20261201-202513` e ANTES de qualquer dado da repetição. O `CRITERIO.md` (sha256 `5c08a8e9…`) não muda.

1. A janela `resultado-20261201-202513` deu `DECISAO: SEM PROVA`. A validade estava completa (VALIDA, rc 0, `seguranca=OK`) e a única causa foi o ruído de A no p2: 1,008%, acima do limite de 1,0% do item 3.5.
2. Vale **uma** repetição da janela completa: o mesmo `lanca-g17.sh` sem opções, o mesmo critério, o mesmo analisador e o mesmo roteiro, e binários do mesmo código.
3. A repetição decide sozinha, pelos itens 3 e 4 do `CRITERIO.md`, sem mudar nada. Nenhum dado da primeira janela entra nela: as duas janelas não se somam nem se comparam para decidir.
4. Se a repetição der SEM PROVA, por qualquer causa, a G17 fecha como SEM PROVA. Não há terceira janela.
5. A única mudança de fonte entre as duas janelas é a constante `HASH_CAMADA_ORIGINAL` em `rust/moe-rt/src/perfil_seg.rs` (a guarda de teste do hash do `camada_gpu.rs`, que estava desatualizada desde a correção da revisão 317). Ela foi corrigida antes da primeira janela e também vale para a repetição. O código de produção não muda.
