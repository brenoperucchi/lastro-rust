# Decisao do exec antes do commit e da janela (29/11/2026)

Revisao nivel 2: rodadas 311 a 316 (6 de 6) aplicadas; a 316 pediu 3 P2 e 1 P3 de classificacao de erro e contencao, todos corrigidos. Verificacao final pelo scout (consulta 15, apos a consulta 14 ter parado por atestacao de ambiente e o Breno/coordenador autorizarem a retomada): os quatro pontos da 316 fecham no contrato vigente, nenhum bloqueador novo, acao necessaria no codigo: nenhuma. Resposta: .herdr/ask/lastro-rust-15/lastro-rust-scout/answer.md.

Fechamento g16f17 (Debian, ~/g5/g16f17-*): 336/336 mutantes detectados, 7 controles rc 1, compila rc 0, test-janela real rc 0, suite so as 2 falhas conhecidas, validate_f dentro do fechamento rc 0 (100 mutantes do analisador, 0 oraculos divergentes), tmp vazio, sem processo vivo.

Hashes (16): CRITERIO bffadd8d5ef44766, analisa e67dfabc57656df2, janela c6263c76526a586a, mutantes 27c5faf2fbfa5e08, test-janela d9ed18c94f622010, lanca 06c1b59f7c50c8e5, PLANO ae419481d9e191cd, CONGELADO a13116104ee83813. Faixas (1,0/0,5/3,0%) e constantes sem mudanca desde o criterio original.

Proximo: commit local (sem push), `lanca-g16f.sh --so-preflight`, `--pretest` (valido, rc 0, sem grupo pendente, Strata ativo), depois a janela completa pelo envelope janela-gpu-strata.sh, com Strata conferido depois. Risco registrado pelo scout: falha persistente de enumeracao pode deixar grupo pendente; conferir grupo e ocupacao da GPU antes de nova execucao.
