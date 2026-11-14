# Variaveis dos roteiros da calibracao (i) CPU x CUDA parcial. Copie para um arquivo local fora do git e preencha.
export LLAMA_SRC=/caminho/do/llama.cpp                   # commit 0893ec98f5eafad36a43a72cd1c3723d72b0d03a, arvore limpa
export LASTRO_REF_BUILD=/caminho/do/build-cpu            # build de referencia so CPU do G-1 (NAO e alterado)
export LASTRO_REF_BUILD_CUDA=/caminho/do/build-cuda      # pasta NOVA, separada do build CPU e do build da arvore do llama.cpp
export CUDA_HOME=/caminho/do/cuda                        # contem bin/nvcc (so para compilar)
export GROOT_GGUF=/caminho/GrootTeam_Groot-19B-A3B-261023-Q8_0.gguf   # sha256 7e414a5e...1882
export G1_SAIDA=/caminho/dos/dumps-cpu-do-G1             # contem g1-p1 e g1-p2 (referencia CPU do G-1)
export G1CAL_SAIDA=/caminho/dos/dumps-cuda               # onde a janela grava g1cal-<config> (fora do git)
export G1CAL_LOGS=/caminho/dos/logs-da-janela            # pasta de logs (noclobber)
export G1CAL_LOCK=/caminho/do/arquivo.lock               # lock de uma janela por vez
