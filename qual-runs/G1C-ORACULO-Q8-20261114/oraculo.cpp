// G1c: oraculo do Q8_0 contra o ggml real (build SO CPU de referencia, fonte do llama.cpp intocado).
//
// Gera casos com sementes fixas e grava, para cada um, o que o proprio ggml calcula:
//   - dequantizacao da linha de pesos (ggml_get_type_traits(Q8_0)->to_float);
//   - ativacao requantizada por duas rotas: from_float_ref (quantize_row_q8_0_ref) e from_float da CPU
//     (ggml_get_type_traits_cpu(Q8_0)->from_float, que no x86 com AVX2 e quantize_row_q8_0 em intrinsecos);
//   - produto Q8_0 x Q8_0: vec_dot da CPU (ggml_get_type_traits_cpu->vec_dot) sobre a ativacao da CPU e sobre a da _ref, e
//     ggml_vec_dot_q8_0_q8_0_generic (simbolo exportado pelo libggml-cpu) sobre a ativacao da CPU;
//   - produto exato em f64 (pesos dequantizados pelo ggml x ativacao f32, soma sequencial em f64) e a soma dos |termos|.
// Uso:  oraculo SAIDA.bin                 (casos sinteticos)
//       oraculo SAIDA.bin LINHA.bin N     (so a linha real: LINHA.bin = bytes Q8_0 de N elementos; 3 ativacoes sinteticas)
// Formato (little-endian):  "G1CQ8002" | u32 ncasos | u32 len + texto de identidade (flags da CPU) |
//   por caso: u8 len + nome | u32 n | w[nb*34] | x[n f32] | w_deq[n f32] | xq_ref[nb*34] | xq_cpu[nb*34] |
//             f32 dot_cpu(w,xq_cpu) | f32 dot_generic(w,xq_cpu) | f32 dot_cpu(w,xq_ref) | f64 exato | f64 soma_abs
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" void ggml_vec_dot_q8_0_q8_0_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

struct Rng {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double u() { return (double)(next() >> 40) / 16777216.0; }          // [0,1)
    float g(float sc) { double a = 0; for (int i = 0; i < 12; i++) a += u(); return (float)((a - 6.0) * sc); }
    uint32_t r(uint32_t m) { return (uint32_t)(next() >> 33) % m; }
};

static const int QK = 32, BB = 34;
using Bytes = std::vector<uint8_t>;

struct Caso { std::string nome; int n; Bytes w; std::vector<float> x; };

static uint16_t f16_de_float(float v) { return ggml_fp32_to_fp16(v); }
static void poe_d(uint8_t * b, uint16_t d) { b[0] = d & 0xff; b[1] = d >> 8; }

// pesos como o quantizador do ggml os produziria, a partir de floats
static Bytes quantiza_ref(const std::vector<float> & v) {
    Bytes b(v.size() / QK * BB);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(v.data(), b.data(), (int64_t)v.size());
    return b;
}

static std::vector<float> gauss(Rng & r, int n, float sc) { std::vector<float> v(n); for (auto & e : v) e = r.g(sc); return v; }

// d f16 "sao" (sem inf/nan): escala moderada aleatoria
static uint16_t d_sao(Rng & r) { return f16_de_float(((int)r.r(2001) - 1000) * 1e-4f); }

static void adiciona(std::vector<Caso> & cs, const char * tag, int n, Bytes w, std::vector<float> x) {
    cs.push_back({std::string(tag), n, std::move(w), std::move(x)});
}

static void gera_sinteticos(std::vector<Caso> & cs) {
    const int tams[] = {32, 64, 2048, 4096};
    Rng r{0x9E3779B97F4A7C15ull};
    for (int n : tams) {
        int nb = n / QK;
        // 0 normal: pesos quantizados pelo ggml a partir de floats, ativacao gaussiana
        adiciona(cs, "normal", n, quantiza_ref(gauss(r, n, 0.05f)), gauss(r, n, 1.0f));
        // 1 pesos em bytes aleatorios (q em [-127,127])
        { Bytes w(nb * BB); for (int b = 0; b < nb; b++) { poe_d(&w[b * BB], d_sao(r)); for (int j = 0; j < QK; j++) w[b * BB + 2 + j] = (uint8_t)(int8_t)((int)r.r(255) - 127); }
          adiciona(cs, "pesos-aleatorios", n, w, gauss(r, n, 1.0f)); }
        // 2 pesos com -128 (o quantizador nunca emite, mas o formato admite)
        { Bytes w(nb * BB); for (int b = 0; b < nb; b++) { poe_d(&w[b * BB], d_sao(r)); for (int j = 0; j < QK; j++) w[b * BB + 2 + j] = (uint8_t)(int8_t)((r.r(4) == 0) ? -128 : (int)r.r(255) - 127); }
          adiciona(cs, "pesos-menos128", n, w, gauss(r, n, 1.0f)); }
        // 3 escalas extremas: maxima, subnormal minima, normal minima, negativa, zero
        { const uint16_t ds[] = {0x7bff, 0x0001, 0x0400, 0xfbff, 0x8001, 0x0000, 0x3c00, 0xb555};
          Bytes w(nb * BB); for (int b = 0; b < nb; b++) { poe_d(&w[b * BB], ds[b % 8]); for (int j = 0; j < QK; j++) w[b * BB + 2 + j] = (uint8_t)(int8_t)((int)r.r(255) - 127); }
          adiciona(cs, "escalas-extremas", n, w, gauss(r, n, 0.5f)); }
        // 4 ativacao com empates em .5: blocos com amax = 127*s (id = 1/s) e valores (k + 0.5) * s
        { std::vector<float> x(n); const float ss[] = {1.0f, 2.0f, 0.5f, 4.0f};
          for (int b = 0; b < nb; b++) { float s = ss[b % 4]; for (int j = 0; j < QK; j++) x[b * QK + j] = ((int)r.r(120) - 60 + 0.5f) * s * ((j % 2) ? 1.f : -1.f); x[b * QK] = 127.0f * s; }
          adiciona(cs, "ativacao-empates", n, quantiza_ref(gauss(r, n, 0.05f)), x); }
        // 5 zeros: pesos todos zero; depois ativacao toda zero
        { Bytes w(nb * BB, 0); adiciona(cs, "pesos-zero", n, w, gauss(r, n, 1.0f));
          adiciona(cs, "ativacao-zero", n, quantiza_ref(gauss(r, n, 0.05f)), std::vector<float>(n, 0.0f)); }
        // 6 ativacao pequena: magnitude por bloco de 1e-8 a 1e-3 (d em f16 subnormal ou zero)
        { std::vector<float> x(n); for (int b = 0; b < nb; b++) { float m = powf(10.0f, -8.0f + 5.0f * (float)r.u()); for (int j = 0; j < QK; j++) x[b * QK + j] = r.g(m); }
          adiciona(cs, "ativacao-pequena", n, quantiza_ref(gauss(r, n, 0.05f)), x); }
        // 7 ativacao grande: magnitude por bloco de 1 a 1e5
        { std::vector<float> x(n); for (int b = 0; b < nb; b++) { float m = powf(10.0f, 5.0f * (float)r.u()); for (int j = 0; j < QK; j++) x[b * QK + j] = r.g(m); }
          adiciona(cs, "ativacao-grande", n, quantiza_ref(gauss(r, n, 0.05f)), x); }
        // 8 cancelamento: segunda metade dos blocos = primeira, ativacao oposta (soma exata = 0)
        if (nb >= 2 && nb % 2 == 0) { Bytes w = quantiza_ref(gauss(r, n, 0.05f)); std::vector<float> x = gauss(r, n, 1.0f);
          for (int b = 0; b < nb / 2; b++) { memcpy(&w[(b + nb / 2) * BB], &w[b * BB], BB); for (int j = 0; j < QK; j++) x[(b + nb / 2) * QK + j] = -x[b * QK + j]; }
          adiciona(cs, "cancelamento", n, w, x); }
    }
}

template <class T> static void poe(FILE * f, const T & v) { fwrite(&v, sizeof(T), 1, f); }

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 4) { fprintf(stderr, "uso: oraculo SAIDA.bin [LINHA.bin N]\n"); return 2; }
    ggml_cpu_init();
    std::vector<Caso> cs;
    if (argc == 2) {
        gera_sinteticos(cs);
    } else {
        int n = atoi(argv[3]);
        FILE * fi = fopen(argv[2], "rb"); if (!fi) { perror("linha"); return 1; }
        Bytes w((size_t)n / QK * BB); if (fread(w.data(), 1, w.size(), fi) != w.size()) { fprintf(stderr, "linha curta\n"); return 1; } fclose(fi);
        Rng r{0xD1B54A32D192ED03ull};
        adiciona(cs, "linha-real-x-gauss1", n, w, gauss(r, n, 1.0f));
        adiciona(cs, "linha-real-x-gauss01", n, w, gauss(r, n, 0.1f));
        std::vector<float> x(n); for (int i = 0; i < n; i++) x[i] = r.g(1.0f) * (i % 97 == 0 ? 30.0f : 1.0f);
        adiciona(cs, "linha-real-x-picos", n, w, x);
    }
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const ggml_type_traits_cpu * tc = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (!tt->to_float || !tt->from_float_ref || !tc->from_float || !tc->vec_dot || tc->vec_dot_type != GGML_TYPE_Q8_0) { fprintf(stderr, "traits do Q8_0 incompletos\n"); return 1; }
    char id[256]; snprintf(id, sizeof id, "avx2=%d fma=%d f16c=%d avx512=%d avx_vnni=%d avx512_vnni=%d nrows=%d", ggml_cpu_has_avx2(), ggml_cpu_has_fma(), ggml_cpu_has_f16c(), ggml_cpu_has_avx512(), ggml_cpu_has_avx_vnni(), ggml_cpu_has_avx512_vnni(), (int)tc->nrows);
    FILE * f = fopen(argv[1], "wb"); if (!f) { perror("saida"); return 1; }
    fwrite("G1CQ8002", 1, 8, f); poe<uint32_t>(f, (uint32_t)cs.size());
    poe<uint32_t>(f, (uint32_t)strlen(id)); fwrite(id, 1, strlen(id), f);
    for (auto & c : cs) {
        int n = c.n, nb = n / QK;
        std::vector<float> wd(n); tt->to_float(c.w.data(), wd.data(), n);
        Bytes xr(nb * BB), xc(nb * BB);
        tt->from_float_ref(c.x.data(), xr.data(), n);
        tc->from_float(c.x.data(), xc.data(), n);
        float d_cpu = 0, d_gen = 0, d_ref = 0;
        tc->vec_dot(n, &d_cpu, 0, c.w.data(), 0, xc.data(), 0, 1);
        ggml_vec_dot_q8_0_q8_0_generic(n, &d_gen, 0, c.w.data(), 0, xc.data(), 0, 1);
        tc->vec_dot(n, &d_ref, 0, c.w.data(), 0, xr.data(), 0, 1);
        double ex = 0, ab = 0; for (int i = 0; i < n; i++) { double t = (double)wd[i] * (double)c.x[i]; ex += t; ab += fabs(t); }
        poe<uint8_t>(f, (uint8_t)c.nome.size()); fwrite(c.nome.data(), 1, c.nome.size(), f);
        poe<uint32_t>(f, (uint32_t)n);
        fwrite(c.w.data(), 1, c.w.size(), f); fwrite(c.x.data(), 4, n, f); fwrite(wd.data(), 4, n, f);
        fwrite(xr.data(), 1, xr.size(), f); fwrite(xc.data(), 1, xc.size(), f);
        poe(f, d_cpu); poe(f, d_gen); poe(f, d_ref); poe(f, ex); poe(f, ab);
    }
    fclose(f);
    fprintf(stderr, "%zu casos; %s\n", cs.size(), id);
    return 0;
}
