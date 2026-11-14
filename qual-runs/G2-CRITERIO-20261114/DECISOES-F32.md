# G2: regras de aceitação do motor F32, gravadas ANTES de qualquer rodada em p3 ou no prompt final (14/11/2026)

Origem: decisão do Breno de 14/11/2026 ~18:58 (`.herdr/DECISAO-BRENO-CALIBRACAO-V2-CRITERIO-F32-KV-G5B-20261114-1858.txt`), que respondeu às perguntas 2 a 4 de `.herdr/PERGUNTAS-AO-BRENO-FASE-A-20261114.md`. A pergunta 1 (F32, sem imitar o ggml) já estava decidida em `.herdr/DECISAO-BRENO-APROVA-PLANO-FASE-A-20261114-1258.txt`.

## Regras aprovadas
(a) O teste estrito de roteamento (ids do top-8 iguais ao llama.cpp, divergência em margem larga é bug) vale no modo emulado, que reproduz o caminho do ggml. No F32 ponta a ponta, trocas de expert não reprovam por si.
(b) No F32 vale a fórmula do plano (seção 3, item 1): limite = max(atol, k × ruído(i)) + k₂ × desvio(ii)(b), onde ruído(i) vem da calibração CPU×CUDA do llama.cpp (só oficial se a regra v2 aprovar) e (ii)(b) é o desvio F32 contra emulado, medido ponta a ponta nos casos de calibração. atol, k, k₂, o denominador do erro relativo e a correspondência de camadas são fixados em `criterio.txt` do G2 antes da validação, sem ambiguidade sobre o que entra no max.
(c) As regras que foram escolhidas olhando o p1 (margem de 0,1 para aceitar troca de argmax, teto de L2 0,5, margem de 2e-4 no roteamento) valem só como sanidade de desenvolvimento e NÃO entram no critério.

## Casos
- Calibração: p1 e p2. O critério da calibração CPU×CUDA (v1 e v2) usa p1 e p2; por isso p2 deixa de ser caso final.
- Finais: p3 e um prompt novo, a escrever e congelar antes de ser usado. Nenhum deles foi lido ou usado para ajustar nada.

## O que continua em aberto
- KV cache em F32 até medir o contexto longo (item 5 do critério); depois a decisão volta ao Breno com os números.
- Os números da calibração CPU×CUDA só viram oficiais se o critério v2 aprovar.
