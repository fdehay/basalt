// tests/kernels/step35_attn_probe.cpp - the Step-3.7-Flash attention geometry against the window kernel (T2.1).
//
// Step-3.7 has 64 query heads on its full layers and 96 on its sliding-window layers, over 8 KV heads: a group ratio
// of 8 (full) and 12 (SWA), with head width 128. The kernels were tested at 24/8 (ratio 3) only. This probe measures,
// rather than assumes:
//   1. head width 128 at ratio 3 and 8 (the window kernel's 128 path): result against a double-precision reference;
//   2. ratio 12 (96 / 8) at head width 128: whether the kernel accepts it at all (GMAX = 8 says no);
//   3. the same call in a child process, because the kernel exits the process on invalid arguments.
// Exit 77 without a GPU.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int HD = 128;
constexpr int NKV = 8;
constexpr int CAP = 96;     // cells of the ring (window 64 keeps the reference short)
constexpr int WIN = 64;
constexpr int T = 4;        // rows of the window
constexpr int POS0 = 80;    // the first row's position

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

// One window at head width HD, `nh` query heads over NKV KV heads, the kernel's own inputs. Returns the max abs error
// against a double-precision reference over the rows' causal sliding windows.
double run_case(int nh) {
    std::mt19937 g(1234u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> q((size_t) T * nh * HD);
    for (float& x : q) x = U(g);
    std::vector<uint16_t> k((size_t) CAP * NKV * HD), v((size_t) CAP * NKV * HD);
    for (auto& x : k) x = basalt::kernels::f16_from_f32(U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(U(g));

    float* dq = dev<float>(q.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* dout = dev<float>((size_t) T * nh * HD);
    ck(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");

    const size_t scells = (size_t) CAP;
    float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(CAP, T, nh, HD) + 1024);
    basalt::kernels::gqa_window_attn(dq, dk, dv, nh, NKV, HD, POS0, T, POS0 + T, WIN, CAP, dscr, (int64_t) scells, dout,
                                     nullptr, false, {}, 0);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> out((size_t) T * nh * HD);
    ck(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");

    double worst = 0;
    const int G = nh / NKV;
    for (int t = 0; t < T; ++t) {
        const int64_t hi = POS0 + T, lo = std::max<int64_t>(0, POS0 + t - WIN + 1);
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / G;
            std::vector<double> s;
            double m = -1e300;
            for (int64_t p = lo; p < hi; ++p) {
                const int cell = (int) (p % CAP);
                double d = 0;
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
                    const int64_t p = lo + (int64_t) j;
                    a += s[j] * h2f(v[((size_t) ((int) (p % CAP)) * NKV + kvh) * HD + i]);
                }
                a /= den;
                const double e = std::fabs(a - out[((size_t) t * nh + h) * HD + i]);
                if (e > worst) worst = e;
            }
        }
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dscr);
    return worst;
}

// The window kernel is NOT causal: every row of a call sees the same upper bound, hi = pos0 + T, and row t's lower bound
// is pos0 + t - window + 1 (gqa_window_attn's contract). The reference below states exactly that; an earlier draft used
// the causal bound hi = pos0 + t + 1 and reported a 2e-2 error that was the reference's, not the kernel's.
// Runs run_case(nh) in a child: a refusal exits the child, so the parent reads the status instead of dying with it.
// Returns true when the child finished with its result (0 = accepted and checked), false when the kernel refused.

// The prompt chunk (gqa_prompt_attn): causal. Row t sits at position pos0 + t and sees cells [0, pos0 + t]. The cache
// holds one cell per position (no ring), fp16, head width HD. Reference in double precision, as above.
double run_prompt(int nh, int hd, int PT, int P0) {
    const int CELLS = P0 + PT;
    std::mt19937 g(777u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> q((size_t) PT * nh * HD);
    for (float& x : q) x = U(g);
    std::vector<uint16_t> k((size_t) CELLS * NKV * HD), v((size_t) CELLS * NKV * HD);
    for (auto& x : k) x = basalt::kernels::f16_from_f32(U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(U(g));

    float* dq = dev<float>(q.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* dout = dev<float>((size_t) PT * nh * HD);
    ck(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    basalt::kernels::gqa_prompt_attn(dq, dk, dv, nh, NKV, P0, PT, dout, nullptr, {}, nullptr, 0, {}, hd);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> out((size_t) PT * nh * HD);
    ck(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");

    double worst = 0;
    const int G = nh / NKV;
    for (int t = 0; t < PT; ++t) {
        const int64_t hi = P0 + t + 1;   // causal: cells [0, pos0 + t]
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / G;
            std::vector<double> s;
            double m = -1e300;
            for (int64_t p = 0; p < hi; ++p) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += (double) q[((size_t) t * nh + h) * HD + i] * h2f(k[((size_t) p * NKV + kvh) * HD + i]);
                d /= std::sqrt((double) HD);
                s.push_back(d);
                m = std::max(m, d);
            }
            double den = 0;
            for (double& x : s) { x = std::exp(x - m); den += x; }
            for (int i = 0; i < HD; ++i) {
                double a = 0;
                for (size_t j = 0; j < s.size(); ++j) a += s[j] * h2f(v[((size_t) j * NKV + kvh) * HD + i]);
                a /= den;
                const double e = std::fabs(a - out[((size_t) t * nh + h) * HD + i]);
                if (e > worst) worst = e;
            }
        }
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    return worst;
}

// The prompt chunk at head width 128, timed: the kernel alone, warmed up, over REPS launches.
double bench_prompt_us(int nh, int hd) {
    constexpr int PT = 300, P0 = 0, CELLS = PT, REPS = 50;
    std::mt19937 g(2026u + (unsigned) nh);
    std::uniform_real_distribution<float> U(-0.5f, 0.5f);
    std::vector<float> q((size_t) PT * nh * HD);
    std::vector<uint16_t> k((size_t) CELLS * NKV * HD), v((size_t) CELLS * NKV * HD);
    for (float& x : q) x = U(g);
    for (auto& x : k) x = basalt::kernels::f16_from_f32(U(g));
    for (auto& x : v) x = basalt::kernels::f16_from_f32(U(g));
    float* dq = dev<float>(q.size());
    uint16_t* dk = dev<uint16_t>(k.size());
    uint16_t* dv = dev<uint16_t>(v.size());
    float* dout = dev<float>((size_t) PT * nh * HD);
    ck(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, k.data(), k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d v");
    const auto launch = [&] {
        basalt::kernels::gqa_prompt_attn(dq, dk, dv, nh, NKV, P0, PT, dout, nullptr, {}, nullptr, 0, {}, hd);
    };
    launch();
    ck(cudaDeviceSynchronize(), "sync warmup");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    ck(cudaEventRecord(t0), "record");
    for (int i = 0; i < REPS; ++i) launch();
    ck(cudaEventRecord(t1), "record");
    ck(cudaEventSynchronize(t1), "sync timing");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    const double us = (double) ms * 1000.0 / REPS;
    const double tflops = 2.0 * PT * (PT + 1) * nh * HD / (us * 1e6);
    std::printf("prompt chunk (fp16), hd128 ratio %d/8: %.1f us/call, %.1f TFLOP/s (%d rows)\n", nh, us, tflops, PT);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    return us;
}

bool accepted_in_child(int nh, double& err) {
    std::fflush(stdout);   // the child inherits the parent's unflushed buffer: flush before forking or lines repeat
    int fds[2];
    if (pipe(fds) != 0) return false;
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        const double e = nh < 0 ? run_prompt(-nh, HD, 6, 0) : run_case(nh);
        if (write(fds[1], &e, sizeof e) != (ssize_t) sizeof e) _exit(3);
        close(fds[1]);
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

// The same prompt check at a chosen geometry: PT rows from position P0 (several tiles, and a non-zero first position).
bool prompt_in_child(int nh, int PT, int P0, double& err) {
    std::fflush(stdout);
    int fds[2];
    if (pipe(fds) != 0) return false;
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        const double e = run_prompt(nh, HD, PT, P0);
        if (write(fds[1], &e, sizeof e) != (ssize_t) sizeof e) _exit(3);
        close(fds[1]);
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
    // The checks run in children: a child forked after CUDA is initialised inherits a broken context. The GPU check
    // runs in a child too; the parent touches CUDA only for the benchmark after every fork is done.
    {
        std::fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            int n = 0;
            const bool any = cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
            _exit(any ? 0 : 77);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) {
            std::printf("SKIP: no GPU\n");
            return 77;
        }
    }

    // 1. head width 128 at ratio 3 (24/8), 8 (64/8, full layers) and 12 (96/8, sliding layers): accepted and correct
    for (int nh : {24, 64, 96}) {
        double err = -1;
        const bool ok = accepted_in_child(nh, err);
        const bool good = ok && err < 1e-2;
        std::printf("hd128 ratio %2d/8 (%2d query heads): %s, max abs error %.3e\n", nh, nh, good ? "accepted" : "NOT accepted or wrong", err);
        if (!good) ++g_fail;
    }


    // 3. the prompt chunk (fp16 cache) at head width 128: the model's three group ratios, several tiles, and rows
    // starting at a non-zero position
    struct PromptCase { int nh, PT, P0; };
    const PromptCase prompt_cases[] = {{24, 6, 0}, {64, 6, 0}, {96, 6, 0}, {96, 70, 0}, {96, 5, 130}};
    for (const PromptCase& c : prompt_cases) {
        double err = -1;
        const bool ok = prompt_in_child(c.nh, c.PT, c.P0, err);
        const bool good = ok && err < 1e-2;
        std::printf("prompt chunk (fp16), hd128 ratio %2d/8, %3d rows at %3d: %s, max abs error %.3e\n", c.nh, c.PT,
                    c.P0, good ? "accepted" : "NOT accepted or wrong", err);
        if (!good) ++g_fail;
    }
    bench_prompt_us(96, HD);

    std::printf("step35 attention probe: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}
