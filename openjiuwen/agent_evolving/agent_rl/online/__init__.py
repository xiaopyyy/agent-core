# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Online RL package."""


def __getattr__(name):
    if name == "LocalOnlineRLCodeAgentConfig":
        from openjiuwen.agent_evolving.agent_rl.online.coding_agent import LocalOnlineRLCodeAgentConfig

        return LocalOnlineRLCodeAgentConfig
    if name == "build_local_online_rl_rail":
        from openjiuwen.agent_evolving.agent_rl.online.coding_agent import build_local_online_rl_rail

        return build_local_online_rl_rail
    if name == "create_local_online_rl_code_agent":
        from openjiuwen.agent_evolving.agent_rl.online.coding_agent import create_local_online_rl_code_agent

        return create_local_online_rl_code_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "LocalOnlineRLCodeAgentConfig",
    "build_local_online_rl_rail",
    "create_local_online_rl_code_agent",
]
