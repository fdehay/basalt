// Step-3.7-Flash adapter (GGUF architecture `step35`): metadata validation, tokenizer, ChatML tool form and the load.
#include "basalt/models/step35/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/step35/meta.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/model.hpp"

#include <charconv>
#include <string_view>

namespace basalt::models::step35 {
namespace {

constexpr const char* kArch = "step35";

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    int planned_spec(const program::CommonOptions&) const override { return 0; }   // no drafter

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // The load plans the dense tensors, the layer split and the sessions: model.cpp.
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<StepModel>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "step35"}; }

    int max_slots() const override { return 1; }

    // One card, or a two-card layer split.
    program::GpuModes gpu_modes() const override { return {0, 2, 0}; }   // one card, or a two-card layer split

    // The session reads its own prompt chunks; keep them on the serving thread.
    bool reads_beside(const program::CommonOptions&) const override { return false; }

    // The template's call form: <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>...</function>\n</tool_call>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.fn_open = "\n<function=";
        f.fn_mid = ">\n";
        f.fn_close = "</function>\n";
        f.param_open = "<parameter=";
        f.param_mid_text = f.param_mid_value = ">\n";
        f.param_close = "\n</parameter>\n";
        f.text_end = "</parameter>";
        f.trigger = "<tool_call>";
        return f;
    }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        const auto read = [&](int& value, int lo, int hi) {
            const std::string_view text(args.next(a.c_str()));
            int parsed = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
            if (error != std::errc{} || end != text.data() + text.size() || parsed < lo || parsed > hi) {
                basalt::log::error("basalt step35", "%s requires an integer in %d..%d", a.c_str(), lo, hi);
                code = 2;
            } else {
                value = parsed;
            }
            return true;
        };
        if (a == "--step35-chunk") return read(o.step35_chunk, 1, kStep35MaxStep);
        if (a == "--step35-cpu-pool") return read(o.step35_cpu_pool, 0, 256);
        if (a == "--step35-tier-pct") return read(o.step35_tier_pct, 10, 98);
        if (a == "--step35-pipeline") return read(o.step35_pipeline, 0, 1);
        if (a == "--step35-vision-gpu") return read(o.step35_vision_gpu, -1, 1);
        if (a == "--step35-promote") return read(o.step35_promote, 0, 1);
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--diag-step35-profile") {
            core::diagnostics().profile = true;
            return true;
        }
        if (a == "--draft-log") {   // basalt-bench records windows even when this model has no drafter
            core::diagnostics().draft_log = args.next("--draft-log");
            return true;
        }
        if (a == "--spec") {   // accepted for the quality gate's teacher-forced windows; there is no drafter
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
            return true;
        }
        return false;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16") {
            basalt::log::error("basalt step35", "--kv %s: only fp16 is implemented", o.kv.c_str());
            return 2;
        }
        return std::nullopt;
    }

    // ChatML: <|im_end|> ends the turn, <|im_start|> opens one, and the reply is the assistant's. <im_patch> is the
    // image placeholder of the template (vision is a later milestone).
    model::TokenNames token_names() const override {
        return {{"<|im_end|>"}, "<|im_start|>", "<im_patch>", "", "assistant", "system"};
    }

    // The GGUF's pre-tokenizer is `deepseek-v3`; its pattern is the qwen35 one (the pack ships the same regex).
    PreTokenizer pretokenizer() const override { return {"deepseek-v3", program::tokenizer::pretok_qwen35}; }

};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::step35
