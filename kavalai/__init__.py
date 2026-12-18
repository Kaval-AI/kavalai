"""
Copyright 2026 OÜ KAVAL AI (registry code 17393877)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Kaval.AI public API.
#
# The names below are the supported, stable import surface. Everything a user
# typically needs is reachable as ``from kavalai import X``. The headline
# entry points are:
#
#   * ``WorkflowEngine`` / ``WorkflowBuilder`` -- define and run workflows.
#   * ``Agent``                                -- the multi-step tool-calling agent.
#   * ``FunctionKernel`` / ``pythontool``      -- register and call tools.
#   * ``OpenAIClient`` / ``GeminiClient`` / ``AnthropicClient`` /
#     ``ScalewayClient`` / ``OllamaClient``     -- LLM backends.
#   * ``PostgresRagService``                   -- index and query embeddings.
#
# The persistence-layer ORM table classes (Agent row, Run, Task, ...) live in
# ``kavalai.db`` to keep the runtime names (``Agent`` the agent,
# ``ModelCallStat`` the stats model) unambiguous at the top level.

from typing import TYPE_CHECKING, Any

from kavalai.workflow import (
    WorkflowEngine,
    WorkflowBuilder,
    WorkflowState,
    WorkflowGraph,
    Node,
    StartNode,
    EndNode,
    LLMNode,
    AgentNode,
    FunctionNode,
    RagQueryNode,
    IfNode,
    SwitchNode,
    RestServer,
    McpServer,
    PythonFunction,
    TemplateModel,
    ArgumentInfo,
    WorkflowException,
    WorkflowTimeoutError,
    evaluate_expression,
    evaluate_bool,
    evaluate_value,
    ExpressionError,
    TaskLogger,
    StatsBridge,
    TokenAccumulator,
    SqliteTaskLogger,
)
from kavalai.workflow.clients import make_client
from kavalai.llm_clients.registry import (
    RegistryError,
    make_rag_service,
    register_embedding_provider,
    register_llm_provider,
    register_rag_service,
    register_answer_cache,
    registered_embedding_providers,
    registered_llm_providers,
    registered_rag_services,
    verify_registrations,
)

from kavalai.agent import Agent, ToolCall
from kavalai.step_schema import ArgRef
from kavalai.run_context import RunContext
from kavalai.telemetry import Telemetry
from kavalai.functionkernel import (
    FunctionKernel,
    FunctionKernelException,
    pythontool,
)

from kavalai.llm_clients.base_client import (
    BaseLlmClient,
    ensure_user_turn,
    LlmClientException,
    LlmClientParameters,
    ChatHistory,
    ChatMessage,
    ModelCallStat,
    ModelStatsReceiver,
    ModelStatsLogger,
    OutputTruncatedError,
)
from kavalai.llm_clients.embeddings import (
    BaseEmbeddingClient,
    make_embedding_client,
    BrowserEmbeddingClient,
)

# The in-browser clients are part of the pyodide-compatible core (they only
# bridge to a JS engine at call time) so they are imported eagerly, unlike the
# provider clients below which pull in optional SDKs.
from kavalai.llm_clients.browser_client import BrowserLLMClient


# The provider LLM clients (``OpenAIClient`` / ``GeminiClient`` /
# ``AnthropicClient`` / ``ScalewayClient`` / ``OllamaClient``) pull in
# optional SDKs that are not part of the pyodide-compatible core (``openai`` /
# ``google-genai`` / ``anthropic`` / ``ollama``). They are resolved lazily via ``__getattr__``
# below so that ``import kavalai`` works in lightweight / pyodide environments
# where only the core dependencies are installed. Install ``kavalai[runtime]``
# (or just the one SDK) to use them.
#
# The table is derived from the registry's built-in provider registrations, so
# the two cannot drift: a provider added there becomes importable here.
def _lazy_clients() -> dict[str, tuple[str, str]]:
    from kavalai.llm_clients.registry import (
        BUILTIN_LLM_PACKAGES,
        _BUILTIN_LLM_PROVIDERS,
    )

    table = {}
    for provider, dotted in _BUILTIN_LLM_PROVIDERS.items():
        package = BUILTIN_LLM_PACKAGES.get(provider)
        if package is None:
            # ``browser`` needs no SDK; it is imported eagerly below.
            continue
        module_path, _, class_name = dotted.rpartition(".")
        table[class_name] = (module_path, package)
    return table


_LAZY_CLIENTS = _lazy_clients()

# A type checker reads the lazy clients from here and never sees the module
# ``__getattr__``, which would otherwise make every misspelt name importable
# as ``Any``. ``tests/test_typing.py`` keeps the block equal to
# ``_LAZY_CLIENTS``.
if TYPE_CHECKING:
    from kavalai.llm_clients.anthropic_client import AnthropicClient
    from kavalai.llm_clients.gemini_client import GeminiClient
    from kavalai.llm_clients.ollama_client import OllamaClient
    from kavalai.llm_clients.openai_client import OpenAIClient
    from kavalai.llm_clients.scaleway_client import ScalewayClient
else:

    def __getattr__(name: str) -> Any:
        """Lazily import optional provider clients (PEP 562)."""
        target = _LAZY_CLIENTS.get(name)
        if target is not None:
            module_path, package = target
            import importlib

            try:
                module = importlib.import_module(module_path)
            except ImportError as exc:
                raise ImportError(
                    f"'{name}' requires the optional '{package}' package. "
                    'Install it with: pip install "kavalai[runtime]"'
                ) from exc
            return getattr(module, name)
        raise AttributeError(f"module 'kavalai' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


from kavalai.llm_clients.streamer import (
    Streamer,
    StreamContent,
    ValueStreamer,
    StreamerTimeoutException,
)

from kavalai.rag import (
    BaseRagService,
    PostgresRagService,
    RagServiceResult,
    SqliteRagService,
)
from kavalai.normalizer import Normalizer, set_default_normalizer
from kavalai.answer_cache import (
    GLOBAL_SCOPE,
    BaseAnswerCache,
    CachedAnswer,
    MemoryAnswerCache,
)
from kavalai.db import EngineOptionsConflictError, db_manager

__all__ = [
    # Workflow engine
    "WorkflowEngine",
    "WorkflowBuilder",
    "WorkflowState",
    "WorkflowGraph",
    "Node",
    "StartNode",
    "EndNode",
    "LLMNode",
    "AgentNode",
    "FunctionNode",
    "RagQueryNode",
    "IfNode",
    "SwitchNode",
    "evaluate_expression",
    "evaluate_bool",
    "evaluate_value",
    "ExpressionError",
    "TaskLogger",
    "StatsBridge",
    "TokenAccumulator",
    "SqliteTaskLogger",
    "Telemetry",
    "make_client",
    # Agent & tools
    "Agent",
    "ToolCall",
    "ArgRef",
    "RunContext",
    "RestServer",
    "McpServer",
    "PythonFunction",
    "TemplateModel",
    "ArgumentInfo",
    "WorkflowException",
    "WorkflowTimeoutError",
    "FunctionKernel",
    "FunctionKernelException",
    "pythontool",
    # LLM & embedding clients
    "BaseLlmClient",
    "ensure_user_turn",
    "LlmClientException",
    "LlmClientParameters",
    "OutputTruncatedError",
    "ChatHistory",
    "ChatMessage",
    "ModelCallStat",
    "ModelStatsReceiver",
    "ModelStatsLogger",
    "OpenAIClient",
    "GeminiClient",
    "AnthropicClient",
    "ScalewayClient",
    "OllamaClient",
    "BrowserLLMClient",
    "BaseEmbeddingClient",
    "make_embedding_client",
    "BrowserEmbeddingClient",
    # Answer cache
    "GLOBAL_SCOPE",
    "BaseAnswerCache",
    "CachedAnswer",
    "MemoryAnswerCache",
    # Backend registration
    "register_llm_provider",
    "register_embedding_provider",
    "register_rag_service",
    "register_answer_cache",
    "registered_llm_providers",
    "registered_embedding_providers",
    "registered_rag_services",
    "verify_registrations",
    "RegistryError",
    "make_rag_service",
    # Streaming
    "Streamer",
    "StreamContent",
    "ValueStreamer",
    "StreamerTimeoutException",
    # RAG, normalization, persistence
    "BaseRagService",
    "PostgresRagService",
    "RagServiceResult",
    "SqliteRagService",
    "Normalizer",
    "set_default_normalizer",
    "db_manager",
    "EngineOptionsConflictError",
]
