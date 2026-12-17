"""The Step-3.7-Flash dialect (GGUF architecture `step35`).

ChatML prompts, as the pack's own template writes them: an optional `Reasoning: <level>` line in the system turn,
JSONSchema tools in a `<tools>` block, and the `<tool_call>` format the template spells out:

    <tool_call>
    <function=NAME>
    <parameter=PARAM>
    VALUE
    </parameter>
    </function>
    </tool_call>

A reply is reasoning in the `` block the generation prompt opens, then the answer, then zero or more calls.
The turn ends at `<|im_end|>` (id 128007). Token 1, the DeepSeek sentence marker, is the file's padding token and
does not end a turn.
"""
from __future__ import annotations

import json
import struct
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

CALL, CALL_END = "<tool_call>", "</tool_call>"
FUNC, FUNC_END = "<function=", "</function>"
PARAM, PARAM_END = "<parameter=", "</parameter>"
THINK_END = "</think>"
IMAGE = "<im_patch>"
MARK0 = 0xF2600                         # the marks of this dialect's own tags while a message is rendered
TOOL_MARKS = {
    FUNC: chr(MARK0),
    FUNC_END: chr(MARK0 + 1),
    PARAM: chr(MARK0 + 2),
    PARAM_END: chr(MARK0 + 3),
    "<|im_start|>": chr(MARK0 + 4),
    "<|im_end|>": chr(MARK0 + 5),
    IMAGE: chr(MARK0 + 6),
}
HOLD = (CALL, CALL_END, FUNC, FUNC_END, PARAM, PARAM_END, THINK_END, "<|im_end|>")

TOOLS_HEAD = "# Tools\n\nYou have access to the following functions in JSONSchema format:\n\n<tools>"
TOOLS_TAIL = """
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...>
...
</function> block must be nested within <tool_call>
...
</tool_call> XML tags
- Required parameters MUST be specified
</IMPORTANT><|im_end|>
"""
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.S)


def _content(value) -> str:
    """The template's render_message_content: text parts joined by spaces, an image as its placeholder."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value["value"] if "value" in value else value["text"]
    if isinstance(value, (list, tuple)):
        out, separate = [], False
        for item in value:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                if separate:
                    out.append(" ")
                out.append(item["value"] if "value" in item else item["text"])
                separate = True
            elif item.get("type") == "image":
                out.append(IMAGE)
                separate = False
        return "".join(out)
    return str(value)


def _argument(value) -> str:
    """The template's rendering of one tool-call argument: containers as JSON, anything else as text."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class Step35Template:
    """Renders the pack's ChatML template. `enable_thinking` off writes the assistant turn without the ``
    opener the template's generation prompt would write; `drop_thinking` keeps earlier turns' reasoning out."""

    def __init__(self, source: str):
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs) -> str:
        enable_thinking = kwargs.pop("enable_thinking", True)
        drop_thinking = kwargs.pop("drop_thinking", None)
        effort_defined = "reasoning_effort" in kwargs
        effort = kwargs.get("reasoning_effort")
        bos = kwargs.get("bos_token", "")
        msgs = [dict(m) for m in messages]

        out = [bos]
        first = msgs[0] if msgs else {}
        if tools:
            out.append("<|im_start|>system\n")
            if effort_defined:
                out.append("Reasoning: " + str(effort) + "\n\n")
            if first.get("role") == "system":
                out.append(_content(first.get("content")) + "\n\n")
            out.append(TOOLS_HEAD)
            for tool in tools:
                out.append("\n" + json.dumps(tool, ensure_ascii=False))
            out.append(TOOLS_TAIL)
        elif first.get("role") == "system":
            out.append("<|im_start|>system\n")
            if effort_defined:
                out.append("Reasoning: " + str(effort) + "\n\n")
            out.append(_content(first.get("content")) + "<|im_end|>\n")
        elif effort_defined:
            out.append("<|im_start|>system\nReasoning: " + str(effort) + "\n\n<|im_end|>\n")

        # the last user turn that is not a tool response: later assistant turns are the tool-call steps whose
        # reasoning the template writes (and drop_thinking removes)
        last_query = len(msgs) - 1
        multi_step = True
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if multi_step and m.get("role") == "user":
                text = _content(m.get("content"))
                if not (text.startswith("<tool_response>") and text.endswith("</tool_response>")):
                    multi_step = False
                    last_query = i

        for i, m in enumerate(msgs):
            role = m.get("role")
            content = _content(m.get("content"))
            if role == "user" or (role == "system" and i != 0):
                role_name = "observation" if role == "system" and m.get("name") == "observation" else role
                out.append("<|im_start|>" + role_name + "\n" + content + "<|im_end|>\n")
            elif role == "assistant":
                # The default only replays reasoning for tool calls in the current turn.
                replay_tool_call = drop_thinking is None and i > last_query and m.get("tool_calls")
                if drop_thinking or (drop_thinking is None and not replay_tool_call):
                    content = _THINK_BLOCK.sub("", content)
                    reasoning = ""
                else:
                    reasoning = m.get("reasoning_content")
                if not isinstance(reasoning, str):
                    if "</think>" in content:
                        reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                        content = content.split("</think>")[-1].lstrip("\n")
                    else:
                        reasoning = ""
                if i > last_query and (drop_thinking is False or (replay_tool_call and reasoning)):
                    out.append("<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n" + content)
                else:
                    out.append("<|im_start|>assistant\n" + content)
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    fn = fn if fn is not None else tc
                    out.append("<tool_call>\n<function=" + str(fn.get("name", "")) + ">\n")
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    if isinstance(args, dict):
                        for name, value in args.items():
                            out.append("<parameter=" + str(name) + ">\n" + _argument(value) + "\n</parameter>\n")
                    out.append("</function>\n</tool_call>")
                out.append("<|im_end|>\n")
            elif role == "tool":
                if i == 0 or msgs[i - 1].get("role") != "tool":
                    out.append("<|im_start|>tool_response\n")
                out.append("<tool_response>" + content + "</tool_response>")
                if i == len(msgs) - 1 or msgs[i + 1].get("role") != "tool":
                    out.append("<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
            if enable_thinking:
                out.append("<think>\n")
        return "".join(out)


class Step35Parser:
    """Incremental parser: reasoning up to `</think>`, then the answer, then `<tool_call>` blocks."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.calls_allowed = bool(tools)
        self.props = {t.get("name"): frontend._tool_properties(t) for t in tools or []}
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.first = True
        self.sub = ""
        self.pname = ""
        self.schema = None
        self.raw = ""

    # ------------------------------------------------------------------ helpers
    def _text(self, out: list, kind: str, text: str) -> None:
        if text:
            out.append(Event(kind, text))

    def _args(self, out: list, name: str, value) -> None:
        if not self.stream_tools:
            return
        piece = json.dumps(name, ensure_ascii=False) + ": " + json.dumps(value, ensure_ascii=False)
        out.append(Event("tool_args", ("{" if self.first else ", ") + piece, call=self.call))
        self.first = False

    def _end_call(self, out: list) -> None:
        if self.call is None:
            return
        if self.stream_tools:
            out.append(Event("tool_args", "{}" if self.first else "}", call=self.call))
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self.call = None
        self.args = {}
        self.first = True
        self.sub = ""

    # ------------------------------------------------------------------ text
    def _reasoning(self, out: list) -> bool:
        end, call = self.buf.find(THINK_END), self.buf.find(CALL)
        if call >= 0 and (end < 0 or call < end):
            self._text(out, "reasoning", self.buf[:call])
            self.buf, self.state = self.buf[call:], "content"
            return True
        if end >= 0:
            self._text(out, "reasoning", self.buf[:end])
            self.buf, self.state = self.buf[end + len(THINK_END):], "content"
            return True
        keep = frontend.hold_back(self.buf, (THINK_END, CALL))
        self._text(out, "reasoning", self.buf[:len(self.buf) - keep])
        self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _content(self, out: list) -> bool:
        call = self.buf.find(CALL)
        if call >= 0:
            self._text(out, "content", self.buf[:call])
            self.buf = self.buf[call + len(CALL):]
            if not self.calls_allowed:
                self._text(out, "content", CALL)
                return True
            self.state, self.sub = "call", "func"
            return True
        keep = frontend.hold_back(self.buf, (CALL,))
        self._text(out, "content", self.buf[:len(self.buf) - keep])
        self.buf = self.buf[len(self.buf) - keep:]
        return False

    # ------------------------------------------------------------------ a call
    def _call(self, out: list) -> bool:
        if self.sub == "func":
            s = self.buf.lstrip()
            if s.startswith(FUNC):
                gt = s.find(">")
                if gt < 0:
                    return False
                name = s[len(FUNC):gt].strip()
                if not name:
                    self.buf, self.state = s, "content"
                    return True
                self.call = ToolCall(name=name, arguments={})
                self.args, self.first = {}, True
                self.buf, self.sub = s[gt + 1:], "params"
                if self.stream_tools:
                    out.append(Event("tool_start", call=self.call))
                return True
            if not s or FUNC.startswith(s):
                return False
            self._text(out, "content", CALL + self.buf)
            self.buf, self.state = "", "content"
            return True
        if self.sub == "params":
            s = self.buf.lstrip()
            if s.startswith(FUNC_END):
                self.buf, self.sub = s[len(FUNC_END):], "call_end"
                return True
            if s.startswith(PARAM):
                gt = s.find(">")
                if gt < 0:
                    return False
                self.pname = s[len(PARAM):gt]
                self.schema = (self.props.get(self.call.name) or {}).get(self.pname)
                self.raw = ""
                self.buf, self.sub = s[gt + 1:], "value"
                return True
            if not s or PARAM.startswith(s) or FUNC_END.startswith(s):
                return False
            self._text(out, "content", CALL + self.buf)
            self.buf, self.state = "", "content"
            return True
        if self.sub == "value":
            end = self.buf.find(PARAM_END)
            if end < 0:
                keep = frontend.hold_back(self.buf, (PARAM_END,))
                self.raw += self.buf[:len(self.buf) - keep]
                self.buf = self.buf[len(self.buf) - keep:]
                return False
            self.raw += self.buf[:end]
            # the template writes a value between its own newlines: drop those, keep the value's own whitespace
            value = frontend._decode_param(self.raw.strip("\n"), self.schema)
            self.args[self.pname] = value
            self._args(out, self.pname, value)
            self.buf, self.sub = self.buf[end + len(PARAM_END):], "params"
            return True
        # the call's own end
        s = self.buf.lstrip()
        if s.startswith(CALL_END):
            self.buf = s[len(CALL_END):]
            self._end_call(out)
            self.state = "content"
            return True
        if not s or CALL_END.startswith(s):
            return False
        self._end_call(out)
        self.state = "content"
        return True

    # ------------------------------------------------------------------ interface
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "content":
                more = self._content(out)
            else:
                more = self._call(out)
            if not more:
                return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.state == "call":
            if self.call is not None and self.stream_tools:
                out.append(Event("tool_args", "{}" if self.first else "}", call=self.call))
            self.call = None
            self.buf = ""          # an incomplete call is not the answer's text
            self.state = "content"
        if self.buf:
            self._text(out, "reasoning" if self.state == "reasoning" else "content", self.buf)
            self.buf = ""
        return out


class Step35(Dialect):
    in_engine_vision = True
    vision_encode_timeout = 1800.0
    vision_startup_label = "vision=step35"
    name = "step35"
    stop_texts = ("<|im_end|>",)
    reasoning_close = "</think>"
    call_newlines = 0
    image_pad = IMAGE
    image_start = ""

    def expand_image_records(self, ids, counts, tok, path):
        """Expand Step3VL tiles into separate embedding runs with the model's framing tokens."""
        record = struct.Struct("<5i")

        def special(text):
            value = tok.encode(text, parse_special=True)
            if len(value) != 1:
                raise ValueError(f"Step35 vision requires the {text} token")
            return value[0]

        pad, overview_start, overview_end, tile_start, tile_end, newline = map(
            special, (IMAGE, "<im_start>", "<im_end>", "<patch_start>", "<patch_end>", "<patch_newline>"))
        output, blocks = [], []
        with open(path, "rb") as source:
            sizes = iter(counts)
            for token in ids:
                if token != pad:
                    output.append(token)
                    continue
                count = next(sizes, None)
                header = source.read(record.size)
                if count is None or len(header) != record.size:
                    raise ValueError("the prompt and its images do not match")
                magic, rows, nx, ny, width = record.unpack(header)
                tiles = nx * ny
                if (magic != 0x31455653 or rows != count or width != 4096 or nx < 0 or ny < 0 or
                        (nx == 0) != (ny == 0) or rows != 169 + 81 * tiles):
                    raise ValueError("invalid Step35 image embeddings")
                for i in range(tiles + 1):
                    overview = i == tiles
                    edge = 13 if overview else 9
                    n = edge * edge
                    data = source.read(n * width * 4)
                    if len(data) != n * width * 4:
                        raise ValueError("short Step35 image embeddings")
                    blocks.extend((record.pack(magic, n, edge, edge, width), data))
                    output.append(overview_start if overview else tile_start)
                    output.extend([pad] * n)
                    output.append(overview_end if overview else tile_end)
                    if not overview and (i + 1) % nx == 0 and i + 1 < tiles:
                        output.append(newline)
            if next(sizes, None) is not None or source.read(1):
                raise ValueError("the prompt and its images do not match")
        with open(path, "wb") as target:
            target.writelines(blocks)
        return output
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        return str(level)

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if "preserve_reasoning" in out:
            out["drop_thinking"] = not out.pop("preserve_reasoning")
        return out

    def template(self, source):
        return Step35Template(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Step35Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), **TOOL_MARKS}
        return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

    def video_text(self, times, rows):
        return ""

    def forced_opening(self, name):
        return CALL + "\n" + FUNC + (name + ">\n" if name else "")
