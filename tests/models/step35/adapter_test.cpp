// tests/models/step35/adapter_test.cpp - the Step-3.7-Flash adapter's tokenizer wiring.
#include "models/step35/adapter.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };
    const auto a = basalt::models::step35::make_adapter();
    check(std::string(a->arch()) == "step35", "architecture");
    const auto ts = a->tokenizer_spec();
    check(ts.vocab_key == "tokenizer.ggml.tokens", "vocab key");
    check(ts.chat_format == "step35", "chat format");
    const auto tn = a->token_names();
    check(tn.eos == std::vector<std::string>{"<|im_end|>"}, "eos");
    check(tn.turn == "<|im_start|>", "turn token");
    check(tn.image_pad == "<im_patch>", "image pad");
    check(tn.reply_role == "assistant", "reply role");

    const auto gm = a->gpu_modes();
    check(gm.peer == 0 && gm.split == 2 && gm.tensor == 0, "one card or a two-card split");
    const auto tf = a->tool_form();
    check(tf.call_open == "<tool_call>" && tf.call_close == "</tool_call>", "tool call markers");
    check(tf.fn_open == "\n<function=" && tf.fn_mid == ">\n" && tf.fn_close == "</function>\n", "function markers");
    check(tf.param_open == "<parameter=" && tf.param_mid_text == ">\n" && tf.param_close == "\n</parameter>\n",
          "parameter markers");
    check(tf.trigger == "<tool_call>" && !tf.json_args, "tool trigger and form");
    {
        const auto o = a->make_options();
        check(!a->finish_flags(*o).has_value(), "default flags");
        o->kv = "fp16";
        check(!a->finish_flags(*o).has_value(), "fp16 KV");
        o->kv = "int8";
        const auto bad = a->finish_flags(*o);
        check(bad && *bad == 2, "int8 KV is refused");
    }

    {
        const auto o = a->make_options();
        char a0[] = "basalt", a1[] = "--draft-log", a2[] = "/tmp/step35-draft.log";
        char* argv[] = {a0, a1, a2};
        int i = 1;
        basalt::model::FlagArgs args(3, argv, i);
        check(a->parse_flag("--draft-log", args, *o, i) && i == 2, "basalt-bench's --draft-log is accepted");
        basalt::core::diagnostics().draft_log.clear();
    }
    {
        const auto o = a->make_options();
        char a0[] = "basalt", a1[] = "--spec", a2[] = "5";
        char* argv[] = {a0, a1, a2};
        int i = 1;
        basalt::model::FlagArgs args(3, argv, i);
        check(a->parse_flag("--spec", args, *o, i) && i == 2 && o->spec == 5 && o->spec_given,
              "the quality gate's --spec is accepted");
        check(a->planned_spec(*o) == 0, "no speculative window is planned");
    }

    const auto pre = a->pretokenizer();
    check(std::string(pre.name) == "deepseek-v3", "pre-tokenizer name");
    check(pre.split != nullptr, "pre-tokenizer split");
    const std::string text = "The capital of France is";
    std::vector<size_t> ends;
    pre.split(text.data(), text.size(), ends);
    std::vector<std::string> pieces;
    size_t at = 0;
    for (size_t e : ends) {
        pieces.push_back(text.substr(at, e - at));
        at = e;
    }
    const std::vector<std::string> want = {"The", " capital", " of", " France", " is"};
    check(pieces == want, "deepseek-v3 split (the qwen35 pattern)");

    std::printf("step35 adapter: %s\n", failures ? "FAILED" : "done");
    return failures ? 1 : 0;
}