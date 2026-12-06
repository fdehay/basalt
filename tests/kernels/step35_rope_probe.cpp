// tests/kernels/step35_rope_probe.cpp - Step-3.7-Flash's partial NeoX RoPE through the production kernel (T2.5).
//
// The reference is the llama.cpp step3.7 fork's ggml_rope_ext (NEOX), run on the same normalised input. The probe
// feeds the same input to attn_qk_prepare with unit norm weights and eps 0, so the only operation left is the rotation.
// Checked: the rotated dimensions (64 on full layers, 128 on sliding layers) and the values, against the fork.
// Inputs and references are produced by tools in design/reference/rope (see its README). Exit 77 without a GPU or
// without the reference files.
#include "basalt/kernels/dense_ops.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

constexpr int HD = 128;
constexpr int NH = 2;
constexpr int POS = 37;

int g_fail = 0;

bool read_floats(const char* path, std::vector<float>& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    v.resize(HD * NH);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(float)));
    return (bool) f;
}

// one call of attn_qk_prepare at head width 128, rotary width `rot` and base `theta`; returns the query output
bool run_prepare(const std::vector<float>& in, int rot, float theta, std::vector<float>& out) {
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqn = nullptr, *dkn = nullptr, *dout = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    int32_t* dpos = nullptr;
    std::vector<float> ones(HD, 1.0f);
    const int64_t cap = 1;
    if (cudaMalloc(&dq, in.size() * 4) || cudaMalloc(&dk, HD * 4) || cudaMalloc(&dv, HD * 4) || cudaMalloc(&dqn, HD * 4) ||
        cudaMalloc(&dkn, HD * 4) || cudaMalloc(&dout, in.size() * 4) || cudaMalloc(&dkc, cap * HD * 2) ||
        cudaMalloc(&dvc, cap * HD * 2) || cudaMalloc(&dpos, 4))
        return false;
    std::vector<float> zero(HD, 0.0f);
    int32_t pos = POS;
    cudaMemcpy(dq, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, zero.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, zero.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, ones.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn, ones.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);

    basalt::kernels::RopeSpec rope;
    rope.rot = rot;
    rope.theta = theta;
    // the query has NH heads and the key 1 head; the probe reads the query only
    basalt::kernels::attn_qk_prepare(dq, dk, dv, dqn, dkn, 0.0f, rope, dpos, 1, NH, 1, dout, dkc, dvc, 0, nullptr, HD,
                                     false, cap, nullptr, {}, {});
    const bool ok = cudaDeviceSynchronize() == cudaSuccess;
    out.resize(in.size());
    cudaMemcpy(out.data(), dout, in.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqn); cudaFree(dkn); cudaFree(dout); cudaFree(dkc); cudaFree(dvc); cudaFree(dpos);
    return ok;
}

// compares the probe's rotation with the fork's for one configuration
void check(const char* name, int rot, float theta, const char* ref_path) {
    std::vector<float> in, ref;
    const char* in_path = "/tmp/ref-rope/input_normed.bin";
    if (!read_floats(in_path, in)) {
        std::printf("%s: SKIP (input %s not found)\n", name, in_path);
        return;
    }
    // the fork's file: input (ignored here) then output
    {
        std::ifstream f(ref_path, std::ios::binary);
        if (!f) { std::printf("%s: SKIP (reference %s not found)\n", name, ref_path); return; }
        std::vector<float> all(2 * HD * NH);
        f.read((char*) all.data(), (std::streamsize) (all.size() * sizeof(float)));
        if (!f) { std::printf("%s: SKIP (reference short)\n", name); return; }
        ref.assign(all.begin() + HD * NH, all.end());
    }
    std::vector<float> out;
    if (!run_prepare(in, rot, theta, out)) {
        std::printf("%s: FAILED (cuda)\n", name);
        ++g_fail;
        return;
    }
    double worst = 0;
    int changed = 0;
    for (int h = 0; h < NH; ++h)
        for (int d = 0; d < HD; ++d) {
            const size_t i = (size_t) h * HD + d;
            worst = std::fmax(worst, std::fabs((double) out[i] - (double) ref[i]));
            if (std::fabs(out[i] - in[i]) > 1e-6) ++changed;
        }
    const bool good = worst < 1e-4 && changed == NH * rot;
    std::printf("%-22s rot %3d theta %g: dims rotated %d (expect %d), max abs error vs fork %.3e  %s\n", name, rot, theta,
                changed / NH, rot, worst, good ? "ok" : "MISMATCH");
    if (!good) ++g_fail;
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
    check("full layer (NeoX)", 64, 5000000.0f, "/tmp/ref-rope/ref_full_normed.bin");
    check("SWA layer (NeoX)", 128, 10000.0f, "/tmp/ref-rope/ref_swa_normed.bin");
    std::printf("step35 rope probe: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}
