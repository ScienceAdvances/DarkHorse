from collections.abc import Callable
from typing import NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, before_model, dynamic_prompt, wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command

from utils.logger_handler import logger
from utils.prompt_loader import load_report_prompts, load_system_prompts


class SupportAgentState(AgentState):
    report_mode: NotRequired[bool]


@wrap_tool_call(state_schema=SupportAgentState)
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    tool_name = request.tool_call["name"]
    logger.info("[tool monitor]执行工具：%s", tool_name)
    logger.info("[tool monitor]传入参数：%s", request.tool_call["args"])

    try:
        result = handler(request)
        logger.info("[tool monitor]工具%s调用成功", tool_name)

        # 最新 LangChain 将可变的执行状态放在 AgentState 中；Runtime context 用于静态依赖。
        if tool_name == "fill_context_for_report" and isinstance(result, ToolMessage):
            return Command(update={"messages": [result], "report_mode": True})
        return result
    except Exception:
        logger.exception("工具%s调用失败", tool_name)
        raise


@before_model(state_schema=SupportAgentState)
def log_before_model(state: SupportAgentState, runtime: Runtime) -> None:
    del runtime
    logger.info("[log_before_model]即将调用模型，带有%s条消息", len(state["messages"]))
    latest_content = state["messages"][-1].content if state["messages"] else ""
    logger.debug("[log_before_model]%s", latest_content)


@dynamic_prompt
def report_prompt_switch(request: ModelRequest) -> str:
    if request.state.get("report_mode", False):
        return load_report_prompts()
    return load_system_prompts()
