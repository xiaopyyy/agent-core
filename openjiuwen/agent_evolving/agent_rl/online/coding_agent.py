# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Convenience factory for a local coding agent with online RL collection."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openjiuwen.agent_evolving.agent_rl.online.rail import RLOnlineRail, TrajectoryUploader
from openjiuwen.core.foundation.llm.model import Model
from openjiuwen.core.foundation.tool import McpServerConfig, Tool, ToolCard
from openjiuwen.core.single_agent.rail.base import AgentRail
from openjiuwen.core.single_agent.schema.agent_card import AgentCard
from openjiuwen.harness import DeepAgent, Workspace, create_deep_agent
from openjiuwen.harness.rails import SysOperationRail
from openjiuwen.harness.schema.agent_mode import AgentMode
from openjiuwen.harness.schema.config import SubAgentConfig


DEFAULT_CODE_AGENT_SYSTEM_PROMPT = """You are an OpenJiuwen coding agent.

Work directly in the user's workspace. Inspect the repository before editing,
make focused changes, and verify them with the most relevant tests or commands.
Prefer small, reviewable diffs and explain any remaining risks clearly.
"""


@dataclass
class LocalOnlineRLCodeAgentConfig:
    """Configuration for :func:`create_local_online_rl_code_agent`.

    The factory builds a normal :class:`DeepAgent` and adds two coding-oriented
    defaults: local filesystem/shell/code tools and an ``RLOnlineRail`` that
    uploads per-invoke trajectories to the online RL gateway.
    """

    model: Model
    workspace: str | Workspace = "."
    gateway_endpoint: str = field(
        default_factory=lambda: os.getenv("TRAJECTORY_GATEWAY_URL", "http://127.0.0.1:18080").rstrip("/")
    )
    gateway_api_key: str = field(default_factory=lambda: os.getenv("TRAJECTORY_GATEWAY_API_KEY", ""))
    tenant_id: Optional[str] = field(default_factory=lambda: os.getenv("RL_ONLINE_TENANT_ID") or None)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    card: Optional[AgentCard] = None
    system_prompt: str = DEFAULT_CODE_AGENT_SYSTEM_PROMPT
    tools: Optional[List[Tool | ToolCard]] = None
    mcps: Optional[List[McpServerConfig]] = None
    subagents: Optional[List[SubAgentConfig | DeepAgent]] = None
    rails: Optional[List[AgentRail]] = None
    skills: Optional[List[str]] = None
    max_iterations: int = 30
    language: Optional[str] = None
    enable_task_planning: bool = True
    enable_task_loop: bool = False
    add_general_purpose_agent: bool = False
    restrict_to_work_dir: bool = True
    session_done_on_invoke_end: bool = True
    parallel_tool_calls: bool = True
    default_mode: AgentMode = AgentMode.NORMAL
    extra_config: Dict[str, Any] = field(default_factory=dict)


def build_local_online_rl_rail(config: LocalOnlineRLCodeAgentConfig) -> RLOnlineRail:
    """Build the online RL rail used by the local coding agent."""

    uploader = TrajectoryUploader(config.gateway_endpoint, api_key=config.gateway_api_key)
    return RLOnlineRail(
        session_id=config.session_id,
        gateway_endpoint=config.gateway_endpoint,
        tenant_id=config.tenant_id,
        uploader=uploader,
        session_done_on_invoke_end=config.session_done_on_invoke_end,
    )


def create_local_online_rl_code_agent(config: LocalOnlineRLCodeAgentConfig) -> DeepAgent:
    """Create a local coding DeepAgent wired to online RL trajectory upload."""

    card = config.card or AgentCard(
        id="local_online_rl_code_agent",
        name="local_online_rl_code_agent",
        description="Local coding agent with online RL trajectory collection.",
    )
    rails: List[AgentRail] = [
        SysOperationRail(with_code_tool=True),
        *(config.rails or []),
        build_local_online_rl_rail(config),
    ]

    return create_deep_agent(
        config.model,
        card=card,
        system_prompt=config.system_prompt,
        tools=config.tools,
        mcps=config.mcps,
        subagents=config.subagents,
        rails=rails,
        enable_task_loop=config.enable_task_loop,
        add_general_purpose_agent=config.add_general_purpose_agent,
        max_iterations=config.max_iterations,
        workspace=config.workspace,
        skills=config.skills,
        language=config.language,
        enable_task_planning=config.enable_task_planning,
        restrict_to_work_dir=config.restrict_to_work_dir,
        default_mode=config.default_mode,
        parallel_tool_calls=config.parallel_tool_calls,
        **config.extra_config,
    )


__all__ = [
    "DEFAULT_CODE_AGENT_SYSTEM_PROMPT",
    "LocalOnlineRLCodeAgentConfig",
    "build_local_online_rl_rail",
    "create_local_online_rl_code_agent",
]
