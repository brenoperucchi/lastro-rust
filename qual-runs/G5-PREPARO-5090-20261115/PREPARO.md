# G5: preparo do computador da 5090 (debian), 15/11/2026

Nada rodou na GPU. O Strata ficou ativo (strata.service active no fim). Sem commit, sem push.

## Inventario
- GPU: RTX 5090, compute capability 12.0 (Blackwell), 32607 MiB, driver 620.70.06. Strata ocupava ~30258 MiB.
- CUDA: nvcc 13.5.37 em /usr/local/cuda (nao esta no PATH). Aceita sm_120 (compilou como sm_120a).
- gcc/g++ 14.2.0, git, make, python3. Rust: cargo em ~/.cargo/bin (fora do PATH nao interativo), toolchain 1.98.0 (a do rust-toolchain.toml).
- cmake NAO existia e sem root/sudo: baixado cmake 3.31.6 (tarball Kitware, sha256 5a1133ff103c71eb5120e2cc3de922733e7d8a26a98ae716397e8676adb367bf) para <home>/g5/tools, sem instalar no sistema.
- Disco: 671 GB livres. RAM 94 GB (58 usados). 28 nucleos.

## O que existe (caminhos relativos a <home> no debian)
- Groot Q8_0: models/gguf-groot/GrootTeam_Groot-19B-A3B-261023-Q8_0.gguf, 20.230.129.536 bytes, sha256 7e414a5e...a1882 (confere).
- Ids e dumps do G-1: .cache/lastro-testes/g1-p2 e g1-p3; `sha256sum -c` com DUMP.sha256 do G4e (22 arquivos) passou. IDS.sha256 do G4f usa os mesmos ids.txt.
- Repo: g5/lastro-rust (git ls-files de HEAD 874ff8b, sem .git, sem .herdr/review nem models). CONGELADO.sha256 do G4e confere. O tokenizador e o GGUF sao lidos pelos binarios; nao ha insumo extra alem de calib-g4d2-p1p2.tsv (esta no repo).
- llama.cpp: g5/llama.cpp, commit 0893ec98f5eafad36a43a72cd1c3723d72b0d03a (arvore limpa).
- llama-server: g5/llama-build-g4f-sm120/bin/llama-server (0.8.0-dev, commit 0893ec9), sha256 5e18caec12dc817a0d29b53cd13cadc6fdb7dd5c6ea8e22d3aaa54ab4481bdaf. Opcoes do build-llamacpp-g4f.sh (Release, GGML_CUDA, NATIVE, LLAMAFILE, CPU_REPACK, CURL off, gcc/g++ do sistema) trocando so CMAKE_CUDA_ARCHITECTURES 86 -> 120. Script: g5/build-llama.sh (CUDA_VISIBLE_DEVICES vazio, -j 12 com nice).
- Lastro: `cargo build --release --locked` e `cargo test --release --no-run --locked` (fechamento_g4e e motor_gpu) ok, a deps do cuda-rust baixaram sem erro.
  - g5/lastro-rust/rust/moe-rt/target/release/deps/fechamento_g4e-2ec20b8f547cbad1 sha256 1cf7a4aaef546ac3e9e9fb70b3587a95258f97f402bebd9f35a9714f52511988
  - g5/lastro-rust/rust/moe-rt/target/release/deps/motor_gpu-1c9184f73f20e850 sha256 54ed27f9323050f3587076e2fb83749e7922fcad5679bab8f3e347dd36fa33b6

## Pendencias e atencao
- Os roteiros janela-g4e.sh e janela-g4f.sh conferem "RTX 3080 Ti, 370.00 W" e usam o UUID da placa; na 5090 vao recusar. Precisam de adaptacao (nova revisao congelada) antes da janela. Tambem tratam o voxtype, nao o Strata: a janela da 5090 deve rodar dentro de janela-gpu-strata.sh.
- Os criterios e metas G4e/G4f foram calibrados na 3080 Ti (VRAM 12 GB); a serie na 5090 e nova.
- O PATH nao inclui cargo, nvcc nem cmake: exportar ~/.cargo/bin, /usr/local/cuda/bin e g5/tools/cmake-3.31.6-linux-x86_64/bin.
- Nada exigiu parar o Strata ou decisao do Breno.
