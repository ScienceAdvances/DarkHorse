import csv
import json
import random
from functools import lru_cache

from langchain_core.tools import tool

from rag.rag_service import RagSummarizeService
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


USER_IDS = [str(user_id) for user_id in range(1001, 1011)]
MONTHS = [f"2025-{month:02d}" for month in range(1, 13)]
external_data: dict[str, dict[str, dict[str, str]]] = {}


@lru_cache(maxsize=1)
def get_rag_service() -> RagSummarizeService:
    """延迟初始化，避免仅导入工具模块时就连接模型和向量库。"""
    return RagSummarizeService()


@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    return get_rag_service().rag_summarize(query)


@tool(description="获取指定城市的天气，以消息字符串的形式返回")
def get_weather(city: str) -> str:
    # 教学用模拟工具：有意返回固定天气，不连接真实天气服务。
    return f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，南风1级，AQI21，最近6小时降雨概率极低"


@tool(description="获取用户所在城市的名称，以纯字符串形式返回")
def get_user_location() -> str:
    # 教学用模拟工具。
    return random.choice(["深圳", "合肥", "杭州"])


@tool(description="获取用户的ID，以纯字符串形式返回")
def get_user_id() -> str:
    # 教学用模拟工具。
    return random.choice(USER_IDS)


@tool(description="获取当前月份，以纯字符串形式返回")
def get_current_month() -> str:
    # 教学用模拟工具：从课程数据覆盖的月份中随机选择。
    return random.choice(MONTHS)


def generate_external_data() -> None:
    if external_data:
        return

    external_data_path = get_abs_path(agent_conf["external_data_path"])
    try:
        with open(external_data_path, newline="", encoding="utf-8") as file_obj:
            for row in csv.DictReader(file_obj):
                user_id = row["用户ID"]
                month = row["时间"]
                external_data.setdefault(user_id, {})[month] = {
                    "特征": row["特征"],
                    "清洁效率": row["清洁效率"],
                    "耗材": row["耗材"],
                    "对比": row["对比"],
                }
    except OSError:
        logger.exception("外部数据文件%s读取失败", external_data_path)
        raise


@tool(description="从外部系统中获取指定用户在指定月份的使用记录，以字符串形式返回；未检索到时返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    generate_external_data()
    try:
        return json.dumps(external_data[user_id][month], ensure_ascii=False)
    except KeyError:
        logger.warning("[fetch_external_data]未能检索到用户%s在%s的使用记录", user_id, month)
        return ""


@tool(description="调用后由中间件切换到报告生成状态；无入参")
def fill_context_for_report() -> str:
    return "已切换到报告生成场景"
