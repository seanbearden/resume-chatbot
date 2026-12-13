import json
import unittest
from unittest.mock import MagicMock, patch

from langchain.memory import ChatMessageHistory, ConversationBufferMemory
from langchain.schema import Document

from tools.chat_agent import ChatAgent, ChatAgentError, RetrieverTool


def _resp(message, status=200):
    r = MagicMock()
    r.status_code = status
    r.text = json.dumps(message)
    r.json.return_value = {"choices": [{"message": message}]}
    return r


class TestChatAgent(unittest.TestCase):

    def setUp(self):
        retriever = MagicMock()
        retriever.get_relevant_documents.return_value = [Document(page_content="PhD, Physics, UC San Diego")]
        self.retriever = retriever
        self.memory = ConversationBufferMemory(
            memory_key="chat_history", chat_memory=ChatMessageHistory(), output_key="output", return_messages=True)
        self.agent = ChatAgent(
            tools=[RetrieverTool("cv_tool", "CV search", retriever)],
            system_prompt="sys", memory=self.memory, model="test-model", reasoning_effort="none")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch("tools.chat_agent.requests.post")
    def test_tool_call_then_answer(self, post):
        post.side_effect = [
            _resp({"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "cv_tool", "arguments": json.dumps({"query": "phd"})}}]}),
            _resp({"content": "UC San Diego."}),
        ]
        out = self.agent({"input": "Where did Sean get his PhD?"})
        self.assertEqual(out["output"], "UC San Diego.")
        self.retriever.get_relevant_documents.assert_called_once_with("phd")
        first_body = post.call_args_list[0].kwargs["json"]
        self.assertEqual(first_body["model"], "test-model")
        self.assertEqual(first_body["reasoning_effort"], "none")
        self.assertNotIn("temperature", first_body)
        self.assertNotIn("functions", first_body)
        second_msgs = post.call_args_list[1].kwargs["json"]["messages"]
        self.assertEqual(second_msgs[-1]["role"], "tool")
        self.assertIn("UC San Diego", second_msgs[-1]["content"])
        # memory saved and replayed on the next turn
        self.assertEqual(len(self.memory.chat_memory.messages), 2)
        post.side_effect = [_resp({"content": "Yes."})]
        self.agent({"input": "Follow-up?"})
        msgs = post.call_args.kwargs["json"]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch("tools.chat_agent.requests.post")
    def test_api_error_raises(self, post):
        post.return_value = _resp({"error": {"code": "model_not_found"}}, status=404)
        with self.assertRaises(ChatAgentError):
            self.agent({"input": "hi"})

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch("tools.chat_agent.requests.post")
    def test_unknown_tool_is_reported_not_raised(self, post):
        post.side_effect = [
            _resp({"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "nope", "arguments": "{}"}}]}),
            _resp({"content": "ok"}),
        ]
        self.assertEqual(self.agent({"input": "x"})["output"], "ok")
        self.assertIn("Tool error", post.call_args.kwargs["json"]["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
