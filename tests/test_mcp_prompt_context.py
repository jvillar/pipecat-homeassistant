import sys
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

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
