import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from tools.session_history import CookieHistory, InMemoryHistory

from tools import load_dict_from_json, load_knowledge_base
from tools.chat_agent import ChatAgent


def _response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=0,
                              cache_creation_input_tokens=0, output_tokens=5),
    )


class TestChatAgent(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()
        self.memory = InMemoryHistory()
        self.agent = ChatAgent(system_prompt="sys", knowledge_base="KB", memory=self.memory,
                               model="claude-haiku-5-5", effort="low", client=self.client)

    def test_answer_request_shape_and_memory(self):
        self.client.messages.create.return_value = _response("UC San Diego.")
        out = self.agent({"input": "Where did Sean get his PhD?"})
        self.assertEqual(out["output"], "UC San Diego.")
        kwargs = self.client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "claude-haiku-5-5")
        self.assertEqual(kwargs["output_config"], {"effort": "low"})
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("thinking", kwargs)
        self.assertIn("KB", kwargs["system"][-1]["text"])
        self.assertEqual(kwargs["system"][-1]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "Where did Sean get his PhD?"}])
        # history replayed on the next turn
        self.client.messages.create.return_value = _response("Yes.")
        self.agent({"input": "Follow-up?"})
        roles = [m["role"] for m in self.client.messages.create.call_args.kwargs["messages"]]
        self.assertEqual(roles, ["user", "assistant", "user"])

    def test_refusal(self):
        self.client.messages.create.return_value = _response("", stop_reason="refusal")
        self.assertIn("can't help", self.agent({"input": "x"})["output"])

    def test_history_starts_with_user(self):
        self.memory._msgs.append({"role": "assistant", "content": "orphan"})
        self.client.messages.create.return_value = _response("ok")
        self.agent({"input": "hi"})
        self.assertEqual(self.client.messages.create.call_args.kwargs["messages"][0]["role"], "user")

    def test_real_knowledge_base_loads(self):
        kb = load_knowledge_base(load_dict_from_json("res/data/documents_info.json"))
        self.assertIn("memcomputing", kb.lower())
        self.assertLess(len(kb), 120_000)


class TestCookieHistory(unittest.TestCase):

    def test_keeps_last_turns_truncated(self):
        sess = {}
        h = CookieHistory(sess, max_turns=2, max_chars=5)
        for n in range(3):
            h.add_turn(f"question{n}", f"answer{n}")
        self.assertEqual(h.messages(), [
            {"role": "user", "content": "quest"}, {"role": "assistant", "content": "answe"},
            {"role": "user", "content": "quest"}, {"role": "assistant", "content": "answe"},
        ])
        self.assertEqual(len(sess["history"]), 2)


if __name__ == "__main__":
    unittest.main()
