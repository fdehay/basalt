"""The Step-3.7-Flash converter rules (tools/convert/arch/step35.py): resolution, the geometry checks, and that quantized
tensors are kept as they are. No real model is needed; the real shard is checked by the engine-side meta test."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arch as A  # noqa: E402
from arch import step35  # noqa: E402
from model_sections import ConvertError  # noqa: E402


def kv(layers=45, **over):
    d = {
        "step35.block_count": layers,
        "step35.embedding_length": 4096,
        "step35.expert_count": 288,
        "step35.expert_used_count": 8,
        "step35.expert_feed_forward_length": 1280,
        "step35.attention.head_count": [64 if i % 4 == 0 else 96 for i in range(layers)],
        "step35.attention.head_count_kv": [8] * layers,
        "step35.attention.sliding_window_pattern": [i % 4 != 0 for i in range(layers)],
        "step35.swiglu_clamp_exp": [0.0] * layers,
        "step35.swiglu_clamp_shexp": [0.0] * layers,
    }
    d.update(over)
    return d


class Step35Rules(unittest.TestCase):
    def setUp(self):
        self.arch = A.for_architecture("step35")

    def test_resolves_to_its_own_rules_not_the_qwen_fallback(self):
        self.assertIsInstance(self.arch, step35.Step35)
        self.assertEqual(self.arch.name, "step35")
        # an unknown architecture still falls back to Qwen, as before
        self.assertNotIsInstance(A.for_architecture("nonexistent"), step35.Step35)

    def test_sidecar_capabilities(self):
        self.assertTrue(self.arch.mmproj_only)
        self.assertEqual(self.arch.projector_type, "step3vl")
        self.assertTrue(self.arch.mtp_gguf_ok)

    def test_mtp_sidecar_metadata(self):
        from gguf_writer import GGUFWriter
        g = GGUFWriter()
        g.add("general.architecture", "step35")
        g.add("step35.block_count", 48)
        g.add("step35.nextn_predict_layers", 3)
        for name in ("token_embd.weight", "output.weight", "output_norm.weight", "rope_freqs.weight"):
            g.add_raw(name, [1], "F32", b"")
        for layer in (45, 46, 47):
            for suffix in ("nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                           "nextn.shared_head_norm.weight", "nextn.shared_head_head.weight", "attn_q.weight"):
                g.add_raw(f"blk.{layer}.{suffix}", [1], "F32", b"")
        with tempfile.TemporaryDirectory() as d:
            path = g.write(Path(d) / "mtp.gguf")
            meta = self.arch.mtp_gguf_meta(path, {"step35.block_count": 45})
            self.assertEqual(meta["section"], "mtp/gguf")
            self.assertEqual(meta["nextn_predict_layers"], 3)
            self.assertEqual(meta["layers"], [45, 46, 47])
            self.assertEqual(meta["bytes"], path.stat().st_size)
            g.add("step35.block_count", 47)
            bad = g.write(Path(d) / "bad.gguf")
            with self.assertRaises(Exception):
                self.arch.mtp_gguf_meta(bad, {"step35.block_count": 45})

    def test_nothing_is_requantized(self):
        self.assertEqual(self.arch.form_table, {})
        for name, t in [("blk.0.ffn_gate_exps.weight", "Q3_K"), ("blk.5.attn_output.weight", "Q4_K"),
                        ("blk.5.attn_v.weight", "Q5_K"), ("output.weight", "Q6_K")]:
            self.assertTrue(self.arch.native(name, t), f"{name} ({t}) must be served as stored")

    def test_accepts_a_complete_geometry(self):
        self.arch.check(kv(), {})

    def test_refuses_a_missing_key(self):
        bad = kv()
        del bad["step35.expert_count"]
        with self.assertRaisesRegex(ConvertError, "missing step35.expert_count"):
            self.arch.check(bad, {})

    def test_refuses_a_per_layer_array_of_the_wrong_length(self):
        bad = kv(**{"step35.attention.head_count": [64] * 44})
        with self.assertRaisesRegex(ConvertError, "head_count must have one entry per layer"):
            self.arch.check(bad, {})

    def test_license_is_apache_2_with_its_full_text(self):
        lic = self.arch.license({})
        self.assertEqual(lic["name"], "Apache-2.0")
        self.assertIn("Apache License", lic["text"])
        self.assertIn("Version 2.0, January 2004", lic["text"])

    def test_default_name(self):
        self.assertEqual(self.arch.default_name("Step-3.7-Flash-Q3_K_M-00001-of-00003.gguf", {"general.name": "Step-3.7"}),
                         "Step-3.7-Flash Q3_K_M")


if __name__ == "__main__":
    unittest.main()
