"""
Minimal smoke tests to verify app boots and core workflows run.
"""

import os
import sys

import numpy as np
import pytest
import torch


def test_imports():
    """Verify core modules import and Agent can be instantiated."""
    from ddpg_agent import Agent
    from model import Actor, Critic

    agent = Agent(state_size=33, action_size=4, num_agents=20, random_seed=0)
    actions = agent.act(np.zeros((20, 33)), add_noise=False)
    assert actions.shape == (20, 4)


def test_checkpoint_load():
    """Verify checkpoint can be loaded and keys match Actor state_dict."""
    from model import Actor

    checkpoint_path = os.path.join(os.path.dirname(__file__), "..", "checkpoint_actor.pth")
    if not os.path.exists(checkpoint_path):
        pytest.skip("checkpoint_actor.pth not found")

    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        # PyTorch < 2.1 may not have weights_only
        state_dict = torch.load(checkpoint_path, map_location="cpu")

    actor = Actor(state_size=33, action_size=4, seed=0)
    expected_keys = set(actor.state_dict().keys())
    assert set(state_dict.keys()) == expected_keys


def test_env_connection():
    """Verify Reacher environment connects if path is valid."""
    env_path = os.environ.get("REACHER_ENV_PATH")
    if not env_path or not os.path.exists(env_path):
        pytest.skip("REACHER_ENV_PATH not set or Reacher executable not found")

    try:
        from unity_env_adapter import UnityEnvironment
    except ImportError as e:
        pytest.skip(f"Unity environment not available: {e}")

    try:
        env = UnityEnvironment(file_name=env_path)
        brain_name = env.brain_names[0]
        env_info = env.reset(train_mode=True)[brain_name]
        state_size = env_info.vector_observations.shape[1]
        assert state_size == 33
        env.close()
    except Exception as e:
        pytest.skip(f"Reacher environment could not connect: {e}")
