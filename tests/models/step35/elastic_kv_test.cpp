// Synthetic Step35 KV allocation: no model weights or expert tier are needed.
#include "basalt/core/vmm.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/model.hpp"
#include "models/step35/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA VMM device: skipped");
        return 77;
    }

    using namespace basalt::models::step35;
    Pack pack;
    pack.geo.n_layers = 2;
    pack.geo.window = 8;
    pack.geo.n_head_kv = {1, 1};
    pack.geo.is_swa = {false, true};

    constexpr int64_t context = 131072;
    constexpr int64_t base = 4096;
    constexpr int64_t row = 128 * sizeof(uint16_t);
    KvCache kv;
    std::string err;
    check(kv_alloc(pack, context, kv, err, nullptr, 8, base, nullptr), "allocate synthetic KV");
    if (failures) return 1;
    check(kv.elastic, "VMM allocation is elastic");
    check(kv.backed_positions == base, "only the initial base is backed");
    check(kv.elastic_k[0] && kv.elastic_v[0], "full layer owns elastic arrays");
    check(!kv.elastic_k[1] && !kv.elastic_v[1], "SWA ring stays a plain allocation");
    check(kv.elastic_k[0]->backed() >= (uint64_t) base * row, "full K has the initial backing");
    check(kv.elastic_v[0]->backed() >= (uint64_t) base * row, "full V has the initial backing");

    void* const address = kv.k[0];
    std::vector<uint8_t> pattern((size_t) base * row, 0x5a);
    check(cudaMemcpy(kv.k[0], pattern.data(), pattern.size(), cudaMemcpyHostToDevice) == cudaSuccess,
          "write initial K cells");
    const uint64_t old_backed = kv.elastic_k[0]->backed();
    check(kv.elastic_k[0]->ensure((uint64_t) 32768 * row, 0, err), "grow the full K array");
    check(kv.k[0] == address, "growth keeps the device address stable");
    check(kv.elastic_k[0]->backed() > old_backed, "growth maps more physical memory");
    std::vector<uint8_t> saved(pattern.size());
    check(cudaMemcpy(saved.data(), kv.k[0], saved.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
          "read retained K cells");
    check(saved == pattern, "growth preserves existing cells");

    kv.elastic_k[0]->trim((uint64_t) base * row);
    check(kv.k[0] == address, "trim keeps the device address stable");
    check(kv.elastic_k[0]->backed() <= old_backed, "trim releases whole extents");
    check(kv.elastic_k[0]->ensure((uint64_t) 32768 * row, 0, err), "regrow after trim");
    check(kv.k[0] == address, "regrowth keeps the device address stable");

    kv_free(kv);
    check(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");

    // Optional real-pack session check. Opening the pack does not load dense weights or experts; this exercises the
    // session's growth and trim hooks with only a one-position grow beyond the 4K base.
    if (argc > 1) {
        StepModel model;
        if (!model.open(argv[1], err)) {
            std::printf("FAIL open session pack: %s\n", err.c_str());
            return 1;
        }
        StepSession session(model, argv[1], 4097);
        const int64_t initial = session.kv_bytes();
        auto grown = session.kv_back(4097);
        if (!grown.ok() && (grown.status == basalt::model::Status::Refused ||
                            grown.message.find("VRAM reserve") != std::string::npos)) {
            std::printf("SKIP real-pack session grow: insufficient free VRAM (%s)\n", grown.message.c_str());
            return 77;
        }
        if (!grown.ok()) std::printf("session grow error: %s\n", grown.message.c_str());
        check(grown.ok(), "session kv_back grows past the base");
        check(session.kv_above_base(), "session reports backing above the base");
        check(session.kv_bytes() > initial, "session reports the added KV bytes");
        const int64_t freed = session.trim_kv(0);
        check(freed > 0, "session trim_kv returns the grown positions");
        check(!session.kv_above_base(), "session trim returns to the base");
        auto regrown = session.kv_back(4097);
        if (!regrown.ok() && (regrown.status == basalt::model::Status::Refused ||
                              regrown.message.find("VRAM reserve") != std::string::npos)) {
            std::printf("SKIP real-pack session regrow: insufficient free VRAM (%s)\n", regrown.message.c_str());
            return 77;
        }
        if (!regrown.ok()) std::printf("session regrow error: %s\n", regrown.message.c_str());
        check(regrown.ok(), "session kv_back regrows after trim");
    }

    std::printf(failures == 0 ? "step35 elastic KV: ok\n" : "step35 elastic KV: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
