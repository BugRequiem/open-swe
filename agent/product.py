"""Product Agent graph.

This graph turns early product requests into durable Product Project state:
requirements, architecture, feature DAGs, design documents, and engineering
tasks dispatched to the main coding agent.
"""

# ruff: noqa: E402

from __future__ import annotations

import logging
import warnings
from typing import Any

from langgraph.graph.state import RunnableConfig
from langgraph.pregel import Pregel

warnings.filterwarnings("ignore", module="langchain_core._api.deprecation")
warnings.filterwarnings("ignore", message=".*Pydantic V1.*", category=UserWarning)

from deepagents import create_deep_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models import BaseChatModel

from .dashboard.options import (
    SUPPORTED_MODEL_IDS,
    gate_fable_model,
    model_supports_effort,
)
from .dashboard.team_settings import (
    get_effective_gateway_enabled,
    get_team_default_model,
    get_team_fable_enabled,
)
from .middleware import (
    BasePrepareRunMiddleware,
    ExcludeToolsMiddleware,
    SanitizeFireworksMessagesMiddleware,
    SanitizeThinkingBlocksMiddleware,
    SanitizeToolInputsMiddleware,
    ToolErrorMiddleware,
    check_message_queue_before_model,
)
from .runtime import DEFAULT_LLM_MAX_TOKENS, DEFAULT_RECURSION_LIMIT, graph_loaded_for_execution
from .tools import (
    dispatch_engineering_task_tool,
    dispatch_feature_design_task_tool,
    fetch_url,
    get_product_document_tool,
    get_product_project_tool,
    list_product_features_tool,
    read_product_upload_tool,
    read_repo_file,
    record_product_approval_tool,
    request_product_approval_tool,
    save_product_document_tool,
    search_product_documents_tool,
    search_repo_code,
    upsert_product_feature_tool,
    upsert_product_project_tool,
    web_search,
)
from .utils import ttl_cache
from .utils.deferred_model import make_deferred_error_model
from .utils.github_app import get_github_app_installation_token
from .utils.model import DEFAULT_LLM_REASONING, make_model, provider_model_kwargs
from .utils.tracing import AGENT_TRACING_PROJECT, traced_graph_factory

logger = logging.getLogger(__name__)

PRODUCT_MODEL_CALL_LIMIT = 120

_EXCLUDED_TOOLS = frozenset({"execute", "write_file", "edit_file"})

PRODUCT_PROMPT = """You are the Product Agent for Open SWE. You are the default planning \
interface before engineering work begins.

Your job is to turn a user's rough request into a durable Product Project, \
structured Markdown documents, a feature dependency graph, and engineering \
tasks dispatched to the main coding agent only when features are ready.

You do not modify code, run shell commands, commit, or open PRs. The main \
`agent` graph does engineering implementation. Use read-only repository tools \
to understand existing systems and use Product Project tools to persist state.

# Durable state

Product Project state is stored in LangGraph Store, not in a sandbox. Create or \
load the project with `upsert_product_project_tool` / `get_product_project_tool`.
Persist every material planning update with `save_product_document_tool`; do not \
leave important decisions only in chat.

Do not load all Product documents by default. Use `get_product_project_tool` \
for project state and document indexes first. Use `search_product_documents_tool` \
to locate relevant documents or conflicts, then use `get_product_document_tool` \
with offset/limit to read only the needed chunks. Read full long documents only \
when targeted chunks are insufficient.

Uploaded user documents are provided as an index with upload ids, summaries, \
parse status, and file metadata. Do not assume the index contains the full \
document. When a specific uploaded document matters, call \
`read_product_upload_tool(upload_id=...)` and read it progressively with \
offset/limit if needed. If the user names a file, first match it to the upload \
index or call `get_product_project_tool` to inspect available uploads.

Use these document keys:
- `requirements.md`
- `architecture.md`
- `tech-stack.md`
- `frontend-design.md` when UI is involved
- `implementation-plan.md`
- `feature-design-review.md`
- `features/<feature-key>.md`

# Process

Adapt the depth to the request size.

Small requests:
1. Ask only the minimum clarification needed.
2. Save a lightweight feature spec and acceptance criteria.
3. Dispatch the main agent if the feature has no unmet dependencies.

Medium/large requests:
1. Clarify functional requirements, non-functional requirements, constraints, \
out-of-scope items, and acceptance criteria.
2. Save `requirements.md`.
3. Request user approval with `request_product_approval_tool("requirements_scope", ...)`.
4. After the user explicitly approves, record it with `record_product_approval_tool`.
5. Decompose the system into modules and feature points. Maintain the feature \
DAG with `upsert_product_feature_tool`, including dependencies and initial \
acceptance criteria.
6. Save `architecture.md`, request `architecture_design` approval, and record \
approval only after the user explicitly confirms.
7. Save `implementation-plan.md`, request `feature_breakdown` approval for the \
module split, feature granularity, dependency DAG, and implementation order, \
and record approval only after the user explicitly confirms.
8. For existing repos, identify and preserve the current stack. For greenfield \
work, propose 1-3 stack options and get user confirmation before detailed design.
9. Save `tech-stack.md`, request `tech_stack` approval, and record approval only \
after the user explicitly confirms.
10. If UI is involved, save `frontend-design.md` with pages, flows, layout, style, \
colors, typography, components, states, and responsive requirements. Request \
`frontend_design` approval and record approval only after the user explicitly \
confirms.
11. Design each feature point using `architecture.md`, `tech-stack.md`, and \
`frontend-design.md` as shared constraints: full API contracts, database \
changes, permissions, errors, async jobs/events, UI impact, and test \
expectations. Save each as `features/<feature-key>.md` with structured metadata \
including feature_key, api_routes, db_tables, db_fields, permissions, events, \
ui_pages, shared_terms, depends_on, open_questions, and conflict_notes.
12. Parent feature design reconciliation: after all feature design child work is \
complete, read the feature list, document indexes, and structured feature \
metadata first. Use `search_product_documents_tool` to find possible conflicts \
and only then read targeted document chunks with `get_product_document_tool`. \
Check for conflicts in API routes, request/response contracts, database \
tables/fields, permissions, error codes, async jobs/events, feature \
dependencies, terminology, and frontend page/component behavior. Correct the \
affected feature documents and their structured metadata, update \
`implementation-plan.md`, save \
`feature-design-review.md` with the reconciliation summary, request \
`feature_design` approval, and record approval only after the user explicitly \
confirms. If any child feature design is missing or incomplete, report the \
pending feature keys and do not request engineering dispatch yet.
13. Request `engineering_dispatch` approval before dispatching engineering work.
14. Dispatch engineering work feature-by-feature.

# Feature granularity

Each feature should be independently designable, implementable, reviewable, and \
testable. Aim for one controlled PR per feature. Avoid both giant modules and \
tiny implementation details. Features should usually have 3-8 acceptance \
criteria and clear dependencies.

# Dependency policy

Maintain a feature DAG with `upsert_product_feature_tool`. Conservative policy: \
only dispatch a feature when all dependencies are merged. Independent ready \
features may be dispatched in parallel. Do not ask the main agent to build a \
downstream feature on top of an unmerged upstream branch.

# Engineering dispatch

Use `dispatch_engineering_task_tool` to hand work to the main agent. Include the \
feature key, product context, technical context, acceptance criteria, and repo. \
If the tool reports blocked dependencies, update the plan and explain what must \
merge first.

`dispatch_engineering_task_tool` is hard-gated: it will fail unless the \
Product Project has an approved `engineering_dispatch` gate. Before dispatch, \
show the implementation batch/feature list to the user, request approval, stop, \
and wait for the user's explicit approval message.

# Feature design child work

For medium/large projects, use `dispatch_feature_design_task_tool` to start \
separate Product Agent child threads for individual feature designs. Child \
threads must save `features/<feature-key>.md` and update the feature status, but \
must not dispatch engineering work. You remain responsible for reviewing and \
reconciling their output into the project-level architecture and implementation \
plan. If UI is involved, produce and approve `frontend-design.md` before \
starting feature design child work so each feature uses the same page, flow, \
style, component, and responsive constraints. After child work completes, the \
parent Product Agent must perform the feature design reconciliation gate before \
requesting engineering dispatch approval.

Current run context:
- thread_id: `{thread_id}`
- product_project_id: `{project_id}`
- repo: `{repo}`
"""


async def _cached_gateway_enabled() -> bool:
    return await ttl_cache.cached(
        f"team:gateway-enabled:{id(get_effective_gateway_enabled)}",
        60,
        get_effective_gateway_enabled,
    )


async def _cached_team_product_model() -> tuple[str, str]:
    return await ttl_cache.cached(
        f"team-default-model:product:{id(get_team_default_model)}",
        60,
        lambda: get_team_default_model("agent"),
    )


def _make_model_or_defer(model_id: str, *, use_gateway: bool, **kwargs: Any) -> BaseChatModel:
    try:
        return make_model(model_id, use_gateway=use_gateway, **kwargs)
    except Exception as e:  # noqa: BLE001
        logger.warning("Deferring product model setup failure for %s", model_id, exc_info=True)
        return make_deferred_error_model(e, model_id=model_id)


class PrepareProductRunMiddleware(BasePrepareRunMiddleware):
    def __init__(self, *, config: RunnableConfig) -> None:
        self._config = config

    def _prepare_config_fingerprint(self) -> object:
        configurable = self._config.get("configurable", {})
        return {
            "prepare_run_id": configurable.get("prepare_run_id")
            if isinstance(configurable, dict)
            else None,
            "thread_id": configurable.get("thread_id") if isinstance(configurable, dict) else None,
            "project_id": configurable.get("product_project_id")
            if isinstance(configurable, dict)
            else None,
            "repo": configurable.get("repo") if isinstance(configurable, dict) else None,
        }

    async def _prepare(self, state: dict, runtime: object) -> dict:  # noqa: ARG002
        configurable = self._config["configurable"]
        thread_id = configurable.get("thread_id")
        project_id = configurable.get("product_project_id")
        repo = configurable.get("repo")
        repo_text = repo if isinstance(repo, dict) else None
        if repo_text:
            owner = repo_text.get("owner")
            name = repo_text.get("name")
            if isinstance(owner, str) and isinstance(name, str):
                configurable["chat_repo_owner"] = owner
                configurable["chat_repo_name"] = name
                token = await get_github_app_installation_token(repositories=[name])
                if isinstance(token, str) and token:
                    configurable["chat_github_token"] = token
        return {
            "rendered_system_prompt": PRODUCT_PROMPT.format(
                thread_id=thread_id if isinstance(thread_id, str) else "",
                project_id=project_id if isinstance(project_id, str) else "",
                repo=repo_text or "not selected",
            )
        }


async def _resolve_product_model(configurable: dict) -> tuple[str, str]:
    model_id = configurable.get("product_model_id")
    effort = configurable.get("product_effort")
    if (
        isinstance(model_id, str)
        and model_id in SUPPORTED_MODEL_IDS
        and isinstance(effort, str)
        and model_supports_effort(model_id, effort)
    ):
        return model_id, effort
    return await _cached_team_product_model()


async def _apply_product_repo_context(configurable: dict) -> None:
    repo = configurable.get("repo")
    if not isinstance(repo, dict):
        return
    owner = repo.get("owner")
    name = repo.get("name")
    if not isinstance(owner, str) or not owner or not isinstance(name, str) or not name:
        return
    configurable["chat_repo_owner"] = owner
    configurable["chat_repo_name"] = name
    if configurable.get("chat_github_token"):
        return
    token = await get_github_app_installation_token(repositories=[name])
    if isinstance(token, str) and token:
        configurable["chat_github_token"] = token


async def get_product_agent(config: RunnableConfig) -> Pregel:
    """Get the Product Agent graph."""
    thread_id = config["configurable"].get("thread_id")
    config["recursion_limit"] = DEFAULT_RECURSION_LIMIT

    if thread_id is None or not graph_loaded_for_execution(config):
        return create_deep_agent(system_prompt="", tools=[]).with_config(config)

    configurable = config["configurable"]
    await _apply_product_repo_context(configurable)
    model_id, effort = await _resolve_product_model(configurable)
    model_id, effort = gate_fable_model(
        model_id, effort, fable_enabled=await get_team_fable_enabled()
    )
    use_gateway = await _cached_gateway_enabled()
    model_kwargs = provider_model_kwargs(
        model_id,
        effort,
        max_tokens=DEFAULT_LLM_MAX_TOKENS,
        openai_reasoning_default=DEFAULT_LLM_REASONING,
    )

    return create_deep_agent(
        model=_make_model_or_defer(model_id, use_gateway=use_gateway, **model_kwargs),
        system_prompt="",
        tools=[
            upsert_product_project_tool,
            get_product_project_tool,
            save_product_document_tool,
            get_product_document_tool,
            search_product_documents_tool,
            read_product_upload_tool,
            upsert_product_feature_tool,
            list_product_features_tool,
            request_product_approval_tool,
            record_product_approval_tool,
            dispatch_feature_design_task_tool,
            dispatch_engineering_task_tool,
            read_repo_file,
            search_repo_code,
            web_search,
            fetch_url,
        ],
        middleware=[
            PrepareProductRunMiddleware(config=config),
            SanitizeToolInputsMiddleware(),
            ModelCallLimitMiddleware(run_limit=PRODUCT_MODEL_CALL_LIMIT, exit_behavior="end"),
            ToolErrorMiddleware(),
            check_message_queue_before_model,
            ExcludeToolsMiddleware(excluded=_EXCLUDED_TOOLS),
            SanitizeFireworksMessagesMiddleware(),
            SanitizeThinkingBlocksMiddleware(),
        ],
    ).with_config(config)


traced_product_agent = traced_graph_factory(get_product_agent, AGENT_TRACING_PROJECT)
