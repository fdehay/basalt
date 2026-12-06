// tests/kernels/step35_decode_probe.cpp - Step-3.7-Flash decode on the window kernel (T2.4).
//
// gqa_decode_attn is fixed at head width 256, so the decode of this model goes through gqa_window_attn, which takes the
// head width (128 or 256). Its window bound is the sliding window; a full-attention layer is the same call with a window
// that covers every cell. Checked against a double-precision reference at the model's two group ratios:
//   full layers : 64 query heads / 8 KV heads (ratio 8), the whole context visible
//   SWA layers  : 96 query heads / 8 KV heads (ratio 12), a 512-cell window
// Decode: a few rows (1..8) at the end of a long context. Exit 77 without a GPU.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int HD = 128;
constexpr int NKV = 8;

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T_> T_* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T_)), "cudaMalloc");
    return (T_*) p;
}

float h2f(uint16_t h) { return basalt::kernels::f32_from_f16(h); }

// One decode window of T rows at positions pos0 .. pos0+T-1 over a cache of `cells` cells (a ring of `cap` cells when
// window < cells). Row t sees positions [max(0, pos0+t-window+1), pos0+t+1): the window kernel's own bound.
double run(int nh, int cells, int T, int window, int pos0, int cap) {
    (void) cells;
    std::mt19937 g(9001u + (unsigned) nh + (unsigned) window);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> q((size_t) T * nh * HD);
    std::vector<uint16_t> k((size_t) cap * NKV * HD), v((size_t) cap * NKV * HD);
    for (auto& x : q) x = U(g);
    for (auto& x : k) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(0.5f * U(g));

    float* dq = dev<float>(q.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* dout = dev<float>((size_t) T * nh * HD);
    ck(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, T, nh, HD) + 1024);

    basalt::kernels::gqa_window_attn(dq, dk, dv, nh, NKV, HD, pos0, T, pos0 + T, window, cap, dscr, (int64_t) cap, dout,
                                     nullptr, false, {}, 0);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> out((size_t) T * nh * HD);
    ck(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");

    double worst = 0;
    const int G = nh / NKV;
    for (int t = 0; t < T; ++t) {
        const int64_t hi = pos0 + t + 1;
        const int64_t lo = std::max<int64_t>(0, pos0 + t - window + 1);
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / G;
            std::vector<double> s;
            double m = -1e300;
            for (int64_t p = lo; p < hi; ++p) {
                double d = 0;
                const int64_t cell = p % cap;
                for (int i = 0; i < HD; ++i) d += (double) q[((size_t) t * nh + h) * HD + i] * h2f(k[((size_t) cell * NKV + kvh) * HD + i]);
                d /= std::sqrt((double) HD);
                s.push_back(d);
                m = std::max(m, d);
            }
            double den = 0;
            for (double& x : s) { x = std::exp(x - m); den += x; }
            for (int i = 0; i < HD; ++i) {
                double a = 0;
                for (size_t j = 0; j < s.size(); ++j) {
                    const int64_t cell = (lo + (int64_t) j) % cap;
                    a += s[j] * h2f(v[((size_t) cell * NKV + kvh) * HD + i]);
                }
                a /= den;
                worst = std::max(worst, std::fabs(a - out[((size_t) t * nh + h) * HD + i]));
            }
        }
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dscr);
    return worst;
}


// The same row through the prompt kernel (contiguous cells 0..pos0) and the window kernel (a ring of cap cells) must
// agree: the session uses the prompt path until the window wraps and the window path after it.
double prompt_vs_window(int nh) {
    constexpr int CAP = 512, POS0 = 511, T = 1;
    std::mt19937 g(4242u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> q((size_t) T * nh * HD);
    std::vector<uint16_t> k((size_t) CAP * NKV * HD), v((size_t) CAP * NKV * HD);
    for (auto& x : q) x = U(g);
    for (auto& x : k) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    float* dq = dev<float>(q.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* d1 = dev<float>((size_t) T * nh * HD);
    float* d2 = dev<float>((size_t) T * nh * HD);
    ck(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(CAP, T, nh, HD) + 1024);
    basalt::kernels::gqa_window_attn(dq, dk, dv, nh, NKV, HD, POS0, T, POS0 + T, CAP, CAP, dscr, CAP, d1,
                                     nullptr, false, {}, 0);
    basalt::kernels::gqa_prompt_attn(dq, dk, dv, nh, NKV, POS0, T, d2, nullptr, {}, nullptr, 0, {}, HD);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> a((size_t) T * nh * HD), b((size_t) T * nh * HD);
    ck(cudaMemcpy(a.data(), d1, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h a");
    ck(cudaMemcpy(b.data(), d2, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h b");
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(d1); cudaFree(d2); cudaFree(dscr);
    return worst;
}



// The same absolute row through two prompt chunks: pos0 512, T 8 (row 6) and pos0 518, T 2 (row 0). Causal, so the
// row sees cells 0..518 in both. The prompt path must be chunk-invariant too (the full-attention layers use it).
double prompt_chunk_invariance(int nh) {
    constexpr int CELLS = 600;
    constexpr int PA = 512, TA = 8, PB = 518, TB = 2;
    std::mt19937 g(99u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> qa((size_t) TA * nh * HD), qb((size_t) TB * nh * HD);
    std::vector<uint16_t> k((size_t) CELLS * NKV * HD), v((size_t) CELLS * NKV * HD);
    for (auto& x : qa) x = U(g);
    for (auto& x : qb) x = U(g);
    for (int i = 0; i < nh * HD; ++i) qb[i] = qa[(size_t) 6 * nh * HD + i];   // row 518 in both
    for (auto& x : k) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    float* dqa = dev<float>(qa.size());
    float* dqb = dev<float>(qb.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* da = dev<float>((size_t) TA * nh * HD);
    float* db = dev<float>((size_t) TB * nh * HD);
    ck(cudaMemcpy(dqa, qa.data(), qa.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qa");
    ck(cudaMemcpy(dqb, qb.data(), qb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qb");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    basalt::kernels::gqa_prompt_attn(dqa, dk, dv, nh, NKV, PA, TA, da, nullptr, {}, nullptr, 0, {}, HD);
    basalt::kernels::gqa_prompt_attn(dqb, dk, dv, nh, NKV, PB, TB, db, nullptr, {}, nullptr, 0, {}, HD);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> a((size_t) TA * nh * HD), b((size_t) TB * nh * HD);
    ck(cudaMemcpy(a.data(), da, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h a");
    ck(cudaMemcpy(b.data(), db, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h b");
    double worst = 0;
    for (int i = 0; i < nh * HD; ++i) worst = std::max(worst, (double) std::fabs(a[(size_t) 6 * nh * HD + i] - b[i]));
    cudaFree(dqa); cudaFree(dqb); cudaFree(dk); cudaFree(dv); cudaFree(da); cudaFree(db);
    return worst;
}


// Causal mode: row t sees only positions <= pos0 + t (a prompt chunk's rows), through the ring.
double run_causal_ring(int nh) {
    constexpr int CAP = 512, WIN = 512, POS0 = 600, T = 4;
    std::mt19937 g(31337u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> q((size_t) T * nh * HD);
    std::vector<uint16_t> k((size_t) CAP * NKV * HD), v((size_t) CAP * NKV * HD);
    for (auto& x : q) x = U(g);
    for (auto& x : k) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    float* dq = dev<float>(q.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* dout = dev<float>((size_t) T * nh * HD);
    ck(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(CAP, T, nh, HD) + 1024);
    basalt::kernels::gqa_window_attn(dq, dk, dv, nh, NKV, HD, POS0, T, POS0 + T, WIN, CAP, dscr, CAP, dout,
                                     nullptr, false, {}, 0, true);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> out((size_t) T * nh * HD);
    ck(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");
    double worst = 0;
    const int G = nh / NKV;
    for (int t = 0; t < T; ++t) {
        const int64_t hi = POS0 + t + 1;
        const int64_t lo = std::max<int64_t>(0, POS0 + t - WIN + 1);
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / G;
            std::vector<double> s;
            double m = -1e300;
            for (int64_t p = lo; p < hi; ++p) {
                const int64_t cell = p % CAP;
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (double) q[((size_t) t * nh + h) * HD + i] * h2f(k[((size_t) cell * NKV + kvh) * HD + i]);
                d /= std::sqrt((double) HD);
                s.push_back(d);
                m = std::max(m, d);
            }
            double den = 0;
            for (double& x : s) { x = std::exp(x - m); den += x; }
            for (int i = 0; i < HD; ++i) {
                double a = 0;
                for (size_t j = 0; j < s.size(); ++j) {
                    const int64_t cell = (lo + (int64_t) j) % CAP;
                    a += s[j] * h2f(v[((size_t) cell * NKV + kvh) * HD + i]);
                }
                a /= den;
                worst = std::max(worst, std::fabs(a - out[((size_t) t * nh + h) * HD + i]));
            }
        }
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dscr);
    return worst;
}


// Same pos0 and the same row 0, different chunk lengths: the SWA path must not depend on how many rows follow.
double window_same_pos0(int nh, int ta, int tb) {
    constexpr int CAP = 512, WIN = 512, POS0 = 512;
    std::mt19937 g(555u + (unsigned) nh + (unsigned) (ta * 16 + tb));
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> qa((size_t) ta * nh * HD), qb((size_t) tb * nh * HD);
    std::vector<uint16_t> k((size_t) CAP * NKV * HD), v((size_t) CAP * NKV * HD);
    for (auto& x : qa) x = U(g);
    for (auto& x : qb) x = U(g);
    for (int i = 0; i < nh * HD; ++i) qb[i] = qa[i];
    for (auto& x : k) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    float* dqa = dev<float>(qa.size());
    float* dqb = dev<float>(qb.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* da = dev<float>((size_t) ta * nh * HD);
    float* db = dev<float>((size_t) tb * nh * HD);
    ck(cudaMemcpy(dqa, qa.data(), qa.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qa");
    ck(cudaMemcpy(dqb, qb.data(), qb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qb");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    float* sa = dev<float>(basalt::kernels::gqa_decode_scratch_floats(WIN + ta, ta, nh, HD) + 1024);
    float* sb = dev<float>(basalt::kernels::gqa_decode_scratch_floats(WIN + tb, tb, nh, HD) + 1024);
    basalt::kernels::gqa_window_attn(dqa, dk, dv, nh, NKV, HD, POS0, ta, POS0 + ta, WIN, CAP, sa, WIN + ta, da,
                                     nullptr, false, {}, 0, true);
    basalt::kernels::gqa_window_attn(dqb, dk, dv, nh, NKV, HD, POS0, tb, POS0 + tb, WIN, CAP, sb, WIN + tb, db,
                                     nullptr, false, {}, 0, true);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> a((size_t) ta * nh * HD), b((size_t) tb * nh * HD);
    ck(cudaMemcpy(a.data(), da, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h a");
    ck(cudaMemcpy(b.data(), db, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h b");
    double worst = 0;
    for (int i = 0; i < nh * HD; ++i) worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
    cudaFree(dqa); cudaFree(dqb); cudaFree(dk); cudaFree(dv); cudaFree(da); cudaFree(db); cudaFree(sa); cudaFree(sb);
    return worst;
}

// The same absolute row (position 518) through two windows that end at the same hi: pos0 512, T 8 (row 6) and
// pos0 518, T 2 (row 0). A row's result must not depend on where its chunk starts.
double window_chunk_invariance(int nh) {
    constexpr int CAP = 512, WIN = 512;
    constexpr int PA = 512, TA = 8, PB = 518, TB = 2, HI = 520;
    std::mt19937 g(777u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> qa((size_t) TA * nh * HD), qb((size_t) TB * nh * HD);
    std::vector<uint16_t> k((size_t) CAP * NKV * HD), v((size_t) CAP * NKV * HD);
    for (auto& x : qa) x = U(g);
    for (auto& x : qb) x = U(g);
    for (int i = 0; i < nh * HD; ++i) qb[i] = qa[(size_t) 6 * nh * HD + i];   // row 518 in both
    for (auto& x : k) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(0.5f * U(g));
    float* dqa = dev<float>(qa.size());
    float* dqb = dev<float>(qb.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* da = dev<float>((size_t) TA * nh * HD);
    float* db = dev<float>((size_t) TB * nh * HD);
    ck(cudaMemcpy(dqa, qa.data(), qa.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qa");
    ck(cudaMemcpy(dqb, qb.data(), qb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qb");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    float* sa = dev<float>(basalt::kernels::gqa_decode_scratch_floats(WIN + TA, TA, nh, HD) + 1024);
    float* sb = dev<float>(basalt::kernels::gqa_decode_scratch_floats(WIN + TB, TB, nh, HD) + 1024);
    basalt::kernels::gqa_window_attn(dqa, dk, dv, nh, NKV, HD, PA, TA, HI, WIN, CAP, sa, WIN + TA, da,
                                     nullptr, false, {}, 0);
    basalt::kernels::gqa_window_attn(dqb, dk, dv, nh, NKV, HD, PB, TB, HI, WIN, CAP, sb, WIN + TB, db,
                                     nullptr, false, {}, 0);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> a((size_t) TA * nh * HD), b((size_t) TB * nh * HD);
    ck(cudaMemcpy(a.data(), da, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h a");
    ck(cudaMemcpy(b.data(), db, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h b");
    double worst = 0;
    for (int i = 0; i < nh * HD; ++i) worst = std::max(worst, (double) std::fabs(a[(size_t) 6 * nh * HD + i] - b[i]));
    cudaFree(dqa); cudaFree(dqb); cudaFree(dk); cudaFree(dv); cudaFree(da); cudaFree(db); cudaFree(sa); cudaFree(sb);
    return worst;
}

// Runs one case in a child process: the kernel exits the process on invalid arguments.
bool in_child(int nh, int cells, int T, int window, int pos0, int cap, double& err) {
    std::fflush(stdout);
    int fds[2];
    if (pipe(fds) != 0) return false;
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        const double e = run(nh, cells, T, window, pos0, cap);
        if (write(fds[1], &e, sizeof e) != (ssize_t) sizeof e) _exit(3);
        _exit(0);
    }
    close(fds[1]);
    int status = 0;
    waitpid(pid, &status, 0);
    bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (ok) ok = read(fds[0], &err, sizeof err) == (ssize_t) sizeof err;
    close(fds[0]);
    return ok;
}

}  // namespace

int main() {
    std::fflush(stdout);
    pid_t gp = fork();
    if (gp == 0) {
        int n = 0;
        _exit(cudaGetDeviceCount(&n) == cudaSuccess && n > 0 ? 0 : 77);
    }
    int gs = 0;
    waitpid(gp, &gs, 0);
    if (!(WIFEXITED(gs) && WEXITSTATUS(gs) == 0)) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    struct Case { const char* name; int nh; int cells; int T; int window; int pos0; int cap; };
    const Case cases[] = {
        {"full layer, ratio 8 (64/8), 4 rows over 3000 cells", 64, 3000, 4, 1 << 20, 3000 - 4, 3000},
        {"SWA layer, ratio 12 (96/8), 4 rows over 3000 cells, window 512", 96, 3000, 4, 512, 3000 - 4, 3000},
        {"SWA layer, ratio 12 (96/8), 8 rows over 1200 cells, window 512", 96, 1200, 8, 512, 1200 - 8, 1200},
        {"SWA ring, ratio 12 (96/8), 4 rows at position 600, 512-cell ring", 96, 512, 4, 512, 600, 512},
    };
    for (const Case& c : cases) {
        double err = -1;
        const bool ok = in_child(c.nh, c.cells, c.T, c.window, c.pos0, c.cap, err);
        const bool good = ok && err < 1e-2;
        std::printf("%-62s %s, max abs error %.3e\n", c.name, good ? "accepted" : "NOT accepted or wrong", err);
        if (!good) ++g_fail;
    }
    for (int nh : {64, 96}) {
        const double e = window_same_pos0(nh, 8, 6);
        const bool good = e < 1e-2;
        std::printf("window same pos0, T=8 vs T=6, ratio %2d/8: %s, max abs error %.3e\n", nh,
                    good ? "same row" : "DIFFERENT", e);
        if (!good) ++g_fail;
    }
    for (int nh : {64, 96}) {
        const double e = run_causal_ring(nh);
        const bool good = e < 1e-2;
        std::printf("causal SWA ring at position 600, ratio %2d/8: %s, max abs error %.3e\n", nh,
                    good ? "accepted" : "NOT accepted or wrong", e);
        if (!good) ++g_fail;
    }
    for (int nh : {64, 96}) {
        const double e = prompt_chunk_invariance(nh);
        const bool good = e < 1e-2;
        std::printf("prompt chunk invariance at position 518, ratio %2d/8: %s, max abs error %.3e\n", nh,
                    good ? "same row" : "DIFFERENT", e);
        if (!good) ++g_fail;
    }
    for (int nh : {64, 96}) {
        const double e = window_chunk_invariance(nh);
        const bool good = e < 1e-2;
        std::printf("window chunk invariance at position 518, ratio %2d/8: %s, max abs error %.3e\n", nh,
                    good ? "same row" : "DIFFERENT", e);
        if (!good) ++g_fail;
    }
    for (int nh : {64, 96}) {
        const double e = prompt_vs_window(nh);
        const bool good = e < 1e-2;
        std::printf("prompt vs window at the wrap boundary, ratio %2d/8: %s, max abs error %.3e\n", nh,
                    good ? "agree" : "DISAGREE", e);
        if (!good) ++g_fail;
    }
    std::printf("step35 decode probe: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}
