import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.core_types import ToolCallParseError
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDeepSeekV4ToolCallFailFast(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="exec",
                    parameters={
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                ),
            )
        ]

    def _parser(self):
        return FunctionCallParser(self.tools, "deepseekv4")

    def _malformed_invoke_name_output(self):
        return (
            "<｜DSML｜tool_calls>\n"
            "<｜DSML｜invoke name=\"wecom doc contents get --json "
            '\'{"docid":"abc"}\'">\n'
            '<｜DSML｜parameter name="command" string="true">'
            "wecom doc contents get --json '{\"docid\":\"abc\"}'"
            "</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

    def test_default_keeps_legacy_empty_tool_call_behavior(self):
        text = self._malformed_invoke_name_output()

        with envs.SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR.override(False):
            normal_text, calls = self._parser().parse_non_stream(text)

        self.assertEqual(normal_text, text)
        self.assertEqual(calls, [])

    def test_non_stream_fail_fast_on_malformed_invoke_name(self):
        text = self._malformed_invoke_name_output()

        with envs.SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR.override(True):
            with self.assertRaisesRegex(
                ToolCallParseError, "no valid invoke block found"
            ):
                self._parser().parse_non_stream(text)

    def test_streaming_fail_fast_on_malformed_invoke_name(self):
        text = self._malformed_invoke_name_output()

        with envs.SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR.override(True):
            with self.assertRaisesRegex(
                ToolCallParseError, "no valid invoke block found"
            ):
                self._parser().parse_stream_chunk(text)

    def test_fail_fast_on_unknown_tool_name(self):
        text = (
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="unknown_tool">\n'
            '<｜DSML｜parameter name="command" string="true">run</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        with envs.SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR.override(True):
            with self.assertRaisesRegex(ToolCallParseError, "unknown tool name"):
                self._parser().parse_non_stream(text)

    def test_valid_tool_call_still_parses_with_fail_fast(self):
        text = (
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="exec">\n'
            '<｜DSML｜parameter name="command" string="true">run</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        with envs.SGLANG_FAIL_FAST_ON_TOOL_CALL_PARSE_ERROR.override(True):
            normal_text, calls = self._parser().parse_non_stream(text)

        self.assertEqual(normal_text, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "exec")
        self.assertEqual(json.loads(calls[0].parameters), {"command": "run"})


if __name__ == "__main__":
    unittest.main()
