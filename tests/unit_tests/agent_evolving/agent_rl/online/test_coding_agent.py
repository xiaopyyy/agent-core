# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from __future__ import annotations

from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig
from openjiuwen.harness.rails import SysOperationRail


def _create_dummy_model() -> Model:
    return Model(
        model_client_config=ModelClientConfig(
            client_provider="OpenAI",
            api_key="test-key",
            api_base="http://test-base",
            verify_ssl=False,
        ),
        model_config=ModelRequestConfig(model="test-model"),
    )


def test_build_local_online_rl_rail_uses_config_values(tmp_path):
    from openjiuwen.agent_evolving.agent_rl.online.coding_agent import (
        LocalOnlineRLCodeAgentConfig,
        build_local_online_rl_rail,
    )
    from openjiuwen.agent_evolving.agent_rl.online.rail import RLOnlineRail

    config = LocalOnlineRLCodeAgentConfig(
        model=_create_dummy_model(),
        workspace=str(tmp_path),
        gateway_endpoint="http://gateway.local",
        gateway_api_key="secret",
        tenant_id="tenant-a",
        session_id="session-a",
        session_done_on_invoke_end=False,
    )

    rail = build_local_online_rl_rail(config)

    assert isinstance(rail, RLOnlineRail)
    assert rail._session_id == "session-a"
    assert rail._tenant_id == "tenant-a"
    assert rail._session_done_on_invoke_end is False
    assert rail._uploader.gateway_endpoint == "http://gateway.local"
    assert rail._uploader.api_key == "secret"


def test_create_local_online_rl_code_agent_mounts_coding_tools_and_online_rail(tmp_path):
    from openjiuwen.agent_evolving.agent_rl.online.coding_agent import (
        LocalOnlineRLCodeAgentConfig,
        create_local_online_rl_code_agent,
    )
    from openjiuwen.agent_evolving.agent_rl.online.rail import RLOnlineRail

    config = LocalOnlineRLCodeAgentConfig(
        model=_create_dummy_model(),
        workspace=str(tmp_path),
        gateway_endpoint="http://gateway.local",
        tenant_id="tenant-a",
        session_id="session-a",
        enable_task_planning=False,
    )

    agent = create_local_online_rl_code_agent(config)
    rails = agent.configured_rails()

    assert agent.card.name == "local_online_rl_code_agent"
    assert agent.deep_config.max_iterations == 30
    assert agent.deep_config.workspace.root_path == str(tmp_path)
    assert any(isinstance(rail, SysOperationRail) and rail._with_code_tool for rail in rails)
    assert any(isinstance(rail, RLOnlineRail) and rail._session_id == "session-a" for rail in rails)


def test_agent_rl_package_exports_local_online_rl_code_agent_api():
    from openjiuwen.agent_evolving.agent_rl import (
        LocalOnlineRLCodeAgentConfig,
        build_local_online_rl_rail,
        create_local_online_rl_code_agent,
    )

    assert LocalOnlineRLCodeAgentConfig.__name__ == "LocalOnlineRLCodeAgentConfig"
    assert callable(build_local_online_rl_rail)
    assert callable(create_local_online_rl_code_agent)
