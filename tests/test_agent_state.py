from typing import Any

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from pydantic import PrivateAttr

from agent.react_agent import ReactAgent


class ToolAwareFakeModel(FakeMessagesListChatModel):
    _recorded_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any):
        del tools, kwargs
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._recorded_messages.append(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_report_tool_switches_agent_state():
    model = ToolAwareFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "fill_context_for_report",
                        "args": {},
                        "id": "call-report-mode",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="报告模式已生效"),
        ]
    )
    agent = ReactAgent(model=model)

    result = agent.agent.invoke(
        {
            "messages": [{"role": "user", "content": "生成我的使用报告"}],
            "report_mode": False,
        }
    )

    assert result["report_mode"] is True
    assert result["messages"][-1].content == "报告模式已生效"
    assert "报告写手" in model._recorded_messages[1][0].content


def test_execute_stream_yields_model_text():
    model = ToolAwareFakeModel(responses=[AIMessage(content="流式回答")])
    agent = ReactAgent(model=model)

    assert "".join(agent.execute_stream("你好")) == "流式回答"
