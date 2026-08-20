import streamlit as st

from agent.react_agent import ReactAgent


st.set_page_config(page_title="智扫通机器人智能客服", page_icon="🤖")
st.title("智扫通机器人智能客服")
st.caption("LangChain 1.x + Ollama 本地 Qwen 教学示例")
st.divider()

if "agent" not in st.session_state:
    st.session_state.agent = None
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("请输入关于扫地机器人或使用报告的问题"):
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if st.session_state.agent is None:
                st.session_state.agent = ReactAgent()
            response = st.write_stream(
                st.session_state.agent.execute_stream(prompt, history=history)
            )
            if not response:
                response = "模型没有返回文本，请检查模型配置或运行日志。"
                st.warning(response)
        except Exception as exc:
            response = f"运行失败：{exc}"
            st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
