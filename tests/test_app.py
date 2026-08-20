from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_loads_without_initializing_the_local_model():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=20)

    assert not app.exception
    assert app.title[0].value == "智扫通机器人智能客服"
    assert len(app.chat_input) == 1
