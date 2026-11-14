// G-1: grava tensores completos (dtype e strides nativos, ver o .shape) do grafo do llama.cpp, por passo, para servir de referencia ao G2 (Lastro).
// Fonte do llama.cpp intocado; este arquivo e compilado fora da arvore dele (ver build-dump.sh).
// Uso: g1-dump -m modelo.gguf -p "texto" [-n passos_decode] --g1-dir pasta --g1-re REGEX [--g1-forca ids.txt]  (demais flags do llama.cpp valem, ex.: -ngl, --no-op-offload, --no-host, -fit)
// --g1-forca (opcional, padrao desligado): ids.txt de outra coleta; o token de entrada do passo k+1 passa a ser o "argmax" do passo k desse arquivo (sequencia forcada), em vez do argmax local. O ids.txt gravado continua com o argmax local.
// Passo 0 = prefill do prompt inteiro; passos 1..n = decode greedy de um token. Arquivos: <pasta>/s<passo>-<nome>.raw e .shape (type=, ne=, nb=, bytes=). Codigos de saida: 0 ok, 1 falha do modelo/decode, 2 uso, 3 falha de gravacao.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <regex>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

struct G1 { std::string dir; std::regex re; int step = 0; bool list = false; std::set<std::string> seen; std::vector<uint8_t> buf; bool fail = false; };

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * g = (G1 *) ud;
    std::string name(t->name);
    if (ask) {
        if (g->list && g->seen.insert(name).second) fprintf(stderr, "G1NAME %s type=%d ne=%ld,%ld,%ld,%ld\n", name.c_str(), (int) t->type, (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3]);
        return std::regex_match(name, g->re);
    }
    size_t n = ggml_nbytes(t);
    g->buf.resize(n);
    ggml_backend_tensor_get(t, g->buf.data(), 0, n);
    std::string base = g->dir + "/s" + std::to_string(g->step) + "-" + name;
 {
        std::ofstream o(base + ".raw", std::ios::binary);
        o.write((const char *) g->buf.data(), n); o.close();
        if (!o) { fprintf(stderr, "G1ERRO gravacao de %s.raw falhou\n", base.c_str()); g->fail = true; return false; }
    }
    std::ofstream sh(base + ".shape");
    sh << "type=" << ggml_type_name(t->type) << " ne=" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3]
       << " nb=" << t->nb[0] << "," << t->nb[1] << "," << t->nb[2] << "," << t->nb[3] << " bytes=" << n << "\n";
    sh.close();
    if (!sh) { fprintf(stderr, "G1ERRO gravacao de %s.shape falhou\n", base.c_str()); g->fail = true; return false; }
    return true;
}

int main(int argc, char ** argv) {
    G1 g; std::string re = "result_output|l_out-.*"; int nsteps = 4; std::string forca;
    std::vector<char *> av; 
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--g1-dir") && i + 1 < argc) g.dir = argv[++i];
        else if (!strcmp(argv[i], "--g1-re") && i + 1 < argc) re = argv[++i];
        else if (!strcmp(argv[i], "--g1-steps") && i + 1 < argc) nsteps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--g1-list")) g.list = true;
        else if (!strcmp(argv[i], "--g1-forca") && i + 1 < argc) forca = argv[++i];
        else av.push_back(argv[i]);
    }
    if (g.dir.empty()) { fprintf(stderr, "faltou --g1-dir\n"); return 2; }
    std::vector<llama_token> forced;   // argmax por passo lido de --g1-forca (vazio = desligado)
    if (!forca.empty()) {
        std::ifstream f(forca); std::string ln;
        if (!f) { fprintf(stderr, "G1ERRO nao abriu --g1-forca %s\n", forca.c_str()); return 2; }
        while (std::getline(f, ln)) {
            std::istringstream is(ln); std::string a, b; long k, v;
            if (is >> a >> k >> b >> v && a == "step" && b == "argmax") { if ((long) forced.size() != k) { fprintf(stderr, "G1ERRO --g1-forca: passos fora de ordem\n"); return 2; } forced.push_back((llama_token) v); }
        }
        if ((int) forced.size() <= nsteps) { fprintf(stderr, "G1ERRO --g1-forca tem %zu passos, pedidos %d\n", forced.size(), nsteps); return 2; }
    }
    std::filesystem::create_directories(g.dir);
    g.re = std::regex(re);
    common_params params; common_init();
    if (!common_params_parse((int) av.size(), av.data(), params, LLAMA_EXAMPLE_DEBUG)) return 1;
    params.cb_eval = cb; params.cb_eval_user_data = &g; params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model(); auto * ctx = init->context();
    if (!model || !ctx) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab));
    std::ofstream ids(g.dir + "/ids.txt");
    if (!ids) { fprintf(stderr, "G1ERRO nao abriu ids.txt\n"); return 3; }
    ids << "prompt_ids:"; for (auto t : toks) ids << " " << t; ids << "\n";
    const int nv = llama_vocab_n_tokens(vocab);
    for (g.step = 0; g.step <= nsteps; g.step++) {
        common_batch batch = common_batch_get_one(ctx, toks);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { fprintf(stderr, "falha no passo %d%s\n", g.step, g.fail ? " (gravacao)" : ""); return g.fail ? 3 : 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        int best = 0; float bv = lg[0], second = -1e30f;
        for (int i = 1; i < nv; i++) { if (lg[i] > bv) { second = bv; bv = lg[i]; best = i; } else if (lg[i] > second) second = lg[i]; }
        ids << "step " << g.step << " argmax " << best << " top1 " << bv << " top2 " << second << " margin " << (bv - second) << "\n";
        toks = { forced.empty() ? best : forced[g.step] };
    }
    ids.close();
    if (!ids || g.fail) { fprintf(stderr, "G1ERRO gravacao incompleta\n"); return 3; }
    llama_backend_free();
    return 0;
}
