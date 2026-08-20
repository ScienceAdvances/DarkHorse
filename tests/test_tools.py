import json

from agent.tools.agent_tools import (
    external_data,
    fetch_external_data,
    generate_external_data,
    get_weather,
)


def test_weather_remains_a_fixed_teaching_stub():
    result = get_weather.invoke({"city": "杭州"})

    assert "杭州" in result
    assert "26摄氏度" in result


def test_external_data_is_valid_json_string():
    external_data.clear()
    generate_external_data()

    result = fetch_external_data.invoke({"user_id": "1001", "month": "2025-01"})

    parsed = json.loads(result)
    assert parsed["特征"].startswith("65㎡公寓")
    assert "清洁效率" in parsed
