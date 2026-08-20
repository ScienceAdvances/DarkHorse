from model.factory import get_chat_model, get_embedding_model


def _clear_model_caches() -> None:
    get_chat_model.cache_clear()
    get_embedding_model.cache_clear()


def test_models_can_be_constructed_without_network_call(monkeypatch):
    monkeypatch.setenv("OLLAMA_VALIDATE_MODEL", "false")
    _clear_model_caches()

    chat_model = get_chat_model()
    embedding_model = get_embedding_model()

    assert chat_model.model == "qwen3.5:9b"
    assert chat_model.base_url == "http://localhost:11434"
    assert chat_model.num_ctx == 8192
    assert chat_model.reasoning is False
    assert embedding_model.model == "qwen3-embedding:0.6b"
    assert embedding_model.base_url == "http://localhost:11434"


def test_environment_can_override_local_models(monkeypatch):
    monkeypatch.setenv("OLLAMA_VALIDATE_MODEL", "false")
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:4b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    _clear_model_caches()

    chat_model = get_chat_model()
    embedding_model = get_embedding_model()

    assert chat_model.model == "qwen3.5:4b"
    assert chat_model.base_url == "http://127.0.0.1:11434"
    assert chat_model.num_ctx == 4096
    assert embedding_model.model == "qwen3-embedding:4b"
