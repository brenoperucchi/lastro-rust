# Limpeza de marcadores nos 30 commits locais (15/11/2026)

Decisao do Breno (15/11/2026, ~06:15): reescrever so os 30 commits ainda nao publicados (de origin/main ate a ponta), trocando o UUID da 3080 Ti e o caminho pessoal do usuario por marcadores. Nada de origin/main foi tocado.

## O que mudou

- UUID da 3080 Ti: trocado por `GPU-00000000-0000-0000-0000-000000000000` (mesmo formato, para os roteiros e testes continuarem validos como texto).
- Caminho pessoal do usuario (`/home/<usuario>`): trocado por `/home/USUARIO`.
- A troca valeu so para arquivos criados pelos 30 commits (nenhum arquivo que ja estava em origin/main foi alterado, incluindo qual-runs/A2-*).
- Manifestos e criterios: onde um manifesto presente na arvore do commit listava o sha256 de um arquivo alterado pela troca, so essa entrada foi recalculada. Entradas de arquivos nao alterados e divergencias antigas (por exemplo identidade-referencia.txt do G-1 e o RELATORIO do G3b editado depois do congelamento) ficaram como estavam.

Nenhuma regra, limite ou numero mudou. So marcadores e as entradas de sha256 dos arquivos que receberam marcador.

## Arquivos alterados na ponta (24)

- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/CRITERIO-v2.sha256
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/CRITERIO.sha256
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/criterio.txt
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/resultado-v2-20261114/janela-v2-extrato.log
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/roda-calibracao-janela-v2.sh
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/roda-calibracao-janela.sh
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/test-roteiro-janela-v2.sh
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/test-roteiro-janela.sh
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/v1/janela-v1-extrato.log
- qual-runs/G2C-FINAL-20261114/p4/execucao-emulado.log
- qual-runs/G2C-FINAL-20261114/p4/execucao-f32.log
- qual-runs/G2C-FINAL-20261114/p4/execucao-livre.log
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/calibracao/analise-p1.md
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/calibracao/analise-p1.txt
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/calibracao/analise-p2.md
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/calibracao/analise-p2.txt
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p3/analise-p3.md
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p3/analise-p3.txt
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p3/execucao-p3.log
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p3/relato-regra-v2.txt
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p4/analise-p4.md
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p4/analise-p4.txt
- qual-runs/G2D-CAMADA-A-CAMADA-20261114/p4/execucao-p4.log
- qual-runs/G4-INTEGRACAO-20261114/DESENHO.md

## Manifestos recalculados

- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/CRITERIO.sha256: 3 entradas (criterio.txt, roda-calibracao-janela.sh, test-roteiro-janela.sh).
- qual-runs/G1-CALIBRACAO-CPU-CUDA-20261114/CRITERIO-v2.sha256: 3 entradas (criterio.txt, roda-calibracao-janela-v2.sh, test-roteiro-janela-v2.sh).
- Nenhum outro manifesto ou criterio de texto listava o sha de um arquivo alterado. A conferencia de todos os manifestos do repo na ponta reescrita deu exatamente o mesmo resultado (mesmos ok e mesmas divergencias antigas) que no historico antigo.

## Reexecucao dos roteiros G1

Os roteiros G1 que traziam o UUID literal (roda-calibracao-janela.sh, roda-calibracao-janela-v2.sh e seus testes) ja foram executados. Para reexecutar, o UUID real da 3080 Ti vem de um arquivo local fora do git (`~/.config/lastro/uuid-3080ti.txt`, modo 600): troque o marcador por esse valor na execucao, sem commitar o resultado.
