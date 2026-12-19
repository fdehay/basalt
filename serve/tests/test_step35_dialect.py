"""The Step-3.7-Flash dialect: ChatML prompts as the pack's template writes them, the reply parsed into reasoning,
answer and `<tool_call>` calls, and the architecture's place in the registry. No engine, no pack."""
import json
import random
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.models import dialect_for
from serve.models.qwen import Qwen
from serve.models.step35 import (CALL, CALL_END, FUNC, FUNC_END, PARAM, PARAM_END, THINK_END, Step35, Step35Parser)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIXTURES / "step35_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "The weather of a city",
          "parameters": {"type": "object",
                         "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                        "when": {"type": "string"}},
                         "required": ["city"]}}]
MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]


def call(name, **args):
    out = CALL + "\n" + FUNC + name + ">\n"
    for key, value in args.items():
        out += PARAM + key + ">\n" + value + "\n" + PARAM_END + "\n"
    return out + FUNC_END + "\n" + CALL_END


def parse(text, thinking=True, tools=TOOLS, cuts=()):
    """(reasoning, answer, calls, streamed arguments) from feeding `text` in pieces cut at `cuts`."""
    parser = Step35Parser(thinking=thinking, tools=tools)
    events, last = [], 0
    for at in sorted(set(c for c in cuts if 0 < c < len(text))):
        events += parser.feed(text[last:at])
        last = at
    events += parser.feed(text[last:]) + parser.finish()
    streamed = {}
    for e in events:
        if e.kind == "tool_args":
            streamed.setdefault(e.call.id, "")
            streamed[e.call.id] += e.text
    return ("".join(e.text for e in events if e.kind == "reasoning"),
            "".join(e.text for e in events if e.kind == "content"),
            [e.call for e in events if e.kind == "tool_call"],
            list(streamed.values()))


def render(messages, tools=None, **kwargs):
    return Step35().template(TEMPLATE).render(messages, tools=tools, **kwargs)


class Registry(unittest.TestCase):
    def test_the_architecture_selects_the_dialect(self):
        self.assertIsInstance(dialect_for("step35"), Step35)
        self.assertNotIsInstance(dialect_for("step35"), Qwen)

    def test_stops_and_caps_are_the_packs_own(self):
        d = Step35()
        self.assertEqual(d.stop_texts, ("<|im_end|>",))
        self.assertEqual(d.reasoning_close, "</think>")
        self.assertTrue(all(d.caps.values()))


class Template(unittest.TestCase):
    """The explicit renderer is the pack's Jinja template for the cases the template itself defines."""

    def check(self, messages, tools=None, **kwargs):
        kwargs.setdefault("drop_thinking", False)   # the template has no drop switch of its own
        self.assertEqual(render(messages, tools, **kwargs),
                         ChatTemplate(TEMPLATE).render(messages, tools=tools, **kwargs))

    def test_a_plain_turn_and_the_generation_prompt(self):
        self.check(MESSAGES)
        self.assertTrue(render(MESSAGES).endswith("<|im_start|>assistant\n<think>\n"))

    def test_system_effort_and_tools(self):
        self.check([{"role": "system", "content": "Be brief."}] + MESSAGES,
                   tools=TOOLS, reasoning_effort="high")

    def test_an_assistant_call_and_its_tool_result(self):
        messages = [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "sure", "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
        self.check(messages, tools=TOOLS)
        prompt = render(messages, tools=TOOLS)
        self.assertIn(call("get_weather", city="Paris", days="3"), prompt)
        self.assertIn("<|im_start|>tool_response\n<tool_response>sunny</tool_response><|im_end|>\n", prompt)

    def test_a_tool_step_keeps_its_reasoning_when_asked(self):
        messages = [{"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "Checking.", "reasoning_content": "Need a tool.",
                     "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                    {"role": "tool", "content": "sunny"}]
        self.check(messages, drop_thinking=False)
        kept = render(messages, drop_thinking=False)
        self.assertIn("<think>\nNeed a tool.\n</think>\nChecking.", kept)
        dropped = render(messages, drop_thinking=True)
        self.assertNotIn("Need a tool.", dropped)
        # the generation prompt still opens the reply's own think block; the earlier tool step has none
        self.assertIn("<|im_start|>assistant\nChecking.", dropped)
        self.assertNotIn("<|im_start|>assistant\n<think>", dropped.rsplit("<|im_start|>assistant\n", 1)[0])

    def test_preservation_replays_completed_turn_by_default(self):
        first = [{"role": "user", "content": "Hi"}]
        followup = first + [{"role": "assistant", "content": "\nHello!", "reasoning_content": "Greet briefly.\n"},
                            {"role": "user", "content": "Can you code in Rust?"}]
        prefix = render(first) + "Greet briefly.\n\n</think>\n\nHello!<|im_end|>\n"
        dialect = Step35()
        self.assertTrue(render(followup, **dialect.template_kwargs({"preserve_reasoning": True})).startswith(prefix))
        self.assertTrue(render(followup).startswith(prefix))
        self.assertNotIn("Greet briefly.", render(followup, **dialect.template_kwargs({"preserve_reasoning": False})))

    def test_thinking_off_writes_a_plain_assistant_turn(self):
        self.assertTrue(render(MESSAGES, enable_thinking=False).endswith("<|im_start|>assistant\n"))
        self.assertNotIn("<think>", render(MESSAGES, enable_thinking=False))

    def test_the_tool_instruction_spells_the_format_the_parser_reads(self):
        prompt = render(MESSAGES, tools=TOOLS)
        self.assertIn("<function=example_function_name>", prompt)
        self.assertIn("<parameter=example_parameter_1>", prompt)
        self.assertIn("</function>\n</tool_call>", prompt)

    def test_effort_levels_are_written_as_given(self):
        self.assertIn("Reasoning: low\n\n", render(MESSAGES, reasoning_effort="low"))
        self.assertEqual(Step35().effort_level(4096), "4096")


class Parser(unittest.TestCase):
    def test_reasoning_answer_and_typed_call(self):
        text = "I need the weather.</think>It is sunny." + call("get_weather", city="Paris", days="3")
        reasoning, answer, calls, streamed = parse(text)
        self.assertEqual((reasoning, answer), ("I need the weather.", "It is sunny."))
        self.assertEqual([(c.name, c.arguments) for c in calls],
                         [("get_weather", {"city": "Paris", "days": 3})])
        self.assertEqual([json.loads(s) for s in streamed], [{"city": "Paris", "days": 3}])

    def test_two_calls_and_a_zero_argument_call(self):
        text = "Checking." + call("get_weather", city="Paris") + call("ping")
        _, answer, calls, streamed = parse(text, thinking=False)
        self.assertEqual(answer, "Checking.")
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"}), ("ping", {})])
        self.assertEqual([json.loads(s) for s in streamed], [{"city": "Paris"}, {}])

    def test_every_split_of_a_reply_parses_the_same_way(self):
        text = "hmm" + THINK_END + "Answer." + call("get_weather", city="Paris", days="3")
        def flat(parsed):
            reasoning, answer, calls, streamed = parsed
            return reasoning, answer, [(c.name, c.arguments) for c in calls], streamed
        once = flat(parse(text))
        rng = random.Random(11)
        for _ in range(60):
            cuts = sorted(rng.sample(range(1, len(text)), rng.randint(1, min(12, len(text) - 1))))
            self.assertEqual(flat(parse(text, cuts=cuts)), once, f"cut at {cuts}")
        self.assertEqual(flat(parse(text, cuts=range(1, len(text)))), once)

    def test_no_tools_offered_leaves_the_call_as_text(self):
        text = "I will " + call("get_weather", city="Paris")
        _, answer, calls, _ = parse(text, thinking=False, tools=None)
        self.assertEqual(calls, [])
        self.assertIn("<function=get_weather>", answer)

    def test_an_incomplete_call_is_not_reported(self):
        text = CALL + "\n" + FUNC + "get_weather>\n" + PARAM + "city>\nParis"
        _, _, calls, streamed = parse(text, thinking=False)
        self.assertEqual(calls, [])
        self.assertEqual([json.loads(s) for s in streamed], [{}])

    def test_the_forced_opening_is_read_back_as_a_call(self):
        dialect = Step35()
        text = dialect.forced_opening("get_weather") + PARAM + "city>\nParis\n" + PARAM_END + "\n" + FUNC_END + "\n" + CALL_END
        _, _, calls, _ = parse(text, thinking=False)
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])
        self.assertEqual(dialect.forced_opening(None), CALL + "\n" + FUNC)

    def test_the_dialects_markers_are_not_forgeable_in_message_text(self):
        tags = Step35().literal_tags(["<|im_start|>", "<|im_end|>"])
        for marker in (CALL, FUNC, PARAM, PARAM_END, FUNC_END, "<|im_start|>", "<|im_end|>", "<im_patch>"):
            self.assertIn(marker, tags)
        self.assertEqual(list(tags)[:2], sorted(tags, key=lambda t: -len(t))[:2])


if __name__ == "__main__":
    unittest.main()
