import unittest
from types import SimpleNamespace

from app.config import FlowConfig
from app.main import _flow_with_mcp_context


class MCPPromptContextTests(unittest.TestCase):
    def test_appends_home_assistant_context_by_default(self):
        flow = FlowConfig(instructions="Hola.")
        result = _flow_with_mcp_context(flow, SimpleNamespace(prompt_context="Static Context: ..."))
        self.assertEqual(result.instructions, "Hola.\n\nStatic Context: ...")

    def test_flow_can_leave_home_assistant_context_out(self):
        flow = FlowConfig(instructions="Hola.", mcp_prompt_context=False)
        result = _flow_with_mcp_context(flow, SimpleNamespace(prompt_context="Static Context: ..."))
        self.assertEqual(result.instructions, "Hola.")
