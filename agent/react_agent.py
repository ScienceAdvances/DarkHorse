from collections.abc import Iterable, Sequence

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel

from agent.tools.agent_tools import (
    fetch_external_data,
    fill_context_for_report,
    get_current_month,
    get_user_id,
    get_user_location,
    get_weather,
    rag_summarize,
)
from agent.tools.middleware import (
    SupportAgentState,
    log_before_model,
    monitor_tool,
    report_prompt_switch,
)
from model.factory import get_chat_model
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    def __init__(self, model: BaseChatModel | None = None):
        self.agent = create_agent(
            model=model or get_chat_model(),
            system_prompt=load_system_prompts(),
            tools=[
                rag_summarize,
                get_weather,
                get_user_location,
                get_user_id,
                get_current_month,
                fetch_external_data,
                fill_context_for_report,
            ],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
            state_schema=SupportAgentState,
        )

    def execute_stream(
        self,
        query: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> Iterable[str]:
        messages = [*(history or []), {"role": "user", "content": query}]
        event_stream = self.agent.stream_events(
            {"messages": messages, "report_mode": False},
            version="v3",
        )

        for message_stream in event_stream.messages:
            for text_delta in message_stream.text:
                if text_delta:
                    yield text_delta


if __name__ == "__main__":
    react_agent = ReactAgent()
    for chunk in react_agent.execute_stream("给我生成我的使用报告"):
        print(chunk, end="", flush=True)
