import os
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Generic, TypeVar

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings

from utils.config_handler import rag_conf
from utils.path_tool import get_abs_path


load_dotenv(get_abs_path(".env"))

ModelT = TypeVar("ModelT", BaseChatModel, Embeddings)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", rag_conf["ollama_base_url"])


class BaseModelFactory(ABC, Generic[ModelT]):
    @abstractmethod
    def generator(self) -> ModelT:
        raise NotImplementedError


class ChatModelFactory(BaseModelFactory[BaseChatModel]):
    def generator(self) -> BaseChatModel:
        return ChatOllama(
            model=os.getenv("OLLAMA_CHAT_MODEL", rag_conf["chat_model_name"]),
            base_url=_ollama_base_url(),
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", rag_conf["chat_num_ctx"])),
            temperature=0,
            reasoning=False,
            validate_model_on_init=_env_bool("OLLAMA_VALIDATE_MODEL", True),
        )


class EmbeddingsFactory(BaseModelFactory[Embeddings]):
    def generator(self) -> Embeddings:
        return OllamaEmbeddings(
            model=os.getenv(
                "OLLAMA_EMBEDDING_MODEL", rag_conf["embedding_model_name"]
            ),
            base_url=_ollama_base_url(),
            validate_model_on_init=_env_bool("OLLAMA_VALIDATE_MODEL", True),
        )


@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    return ChatModelFactory().generator()


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    return EmbeddingsFactory().generator()
