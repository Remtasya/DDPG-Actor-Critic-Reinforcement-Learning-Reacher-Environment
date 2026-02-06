"""
Compatibility adapter that wraps mlagents_envs.UnityEnvironment and exposes
the legacy unityagents API (brain_names, env.brains, reset(train_mode)[brain_name],
step(actions)[brain_name], vector_observations, rewards, local_done).
"""

import numpy as np
from typing import Optional, Dict, Any

try:
    from mlagents_envs.environment import UnityEnvironment as _UnityEnvironment
    from mlagents_envs.base_env import ActionTuple, DecisionSteps, TerminalSteps
    _MLAGENTS_AVAILABLE = True
except ImportError:
    _MLAGENTS_AVAILABLE = False
    _UnityEnvironment = None

try:
    from unityagents import UnityEnvironment as _LegacyUnityEnvironment
    _LEGACY_AVAILABLE = True
except ImportError:
    _LegacyUnityEnvironment = None
    _LEGACY_AVAILABLE = False


class _LegacyBrainInfo:
    """Mimics the legacy BrainInfo structure."""
    __slots__ = ('vector_observations', 'rewards', 'local_done', 'agents')

    def __init__(self, vector_observations: np.ndarray, rewards: np.ndarray,
                 local_done: np.ndarray, agents: list):
        self.vector_observations = vector_observations
        self.rewards = rewards
        self.local_done = local_done
        self.agents = agents


class _LegacyBrain:
    """Mimics the legacy Brain structure."""
    __slots__ = ('vector_action_space_size',)

    def __init__(self, vector_action_space_size: int):
        self.vector_action_space_size = vector_action_space_size


def _steps_to_brain_info(decision_steps: DecisionSteps,
                         terminal_steps: TerminalSteps,
                         behavior_name: str) -> _LegacyBrainInfo:
    """
    Merge DecisionSteps and TerminalSteps into legacy BrainInfo format.
    Produces unified arrays with all agents in sorted order by agent_id.
    """
    all_agent_ids = []
    obs_list = []
    reward_list = []
    done_list = []

    def add_from_decision():
        for i, aid in enumerate(decision_steps.agent_id):
            all_agent_ids.append(int(aid))
            obs_list.append(decision_steps.obs[0][i])
            reward_list.append(float(decision_steps.reward[i]))
            done_list.append(False)

    def add_from_terminal():
        for i, aid in enumerate(terminal_steps.agent_id):
            all_agent_ids.append(int(aid))
            obs_list.append(terminal_steps.obs[0][i])
            reward_list.append(float(terminal_steps.reward[i]))
            done_list.append(True)

    add_from_decision()
    add_from_terminal()

    if not all_agent_ids:
        return _LegacyBrainInfo(
            vector_observations=np.zeros((0, 0), dtype=np.float32),
            rewards=np.zeros(0, dtype=np.float32),
            local_done=np.zeros(0, dtype=bool),
            agents=[],
        )

    # Sort by agent_id for consistent ordering
    sorted_indices = np.argsort(all_agent_ids)
    agent_ids_sorted = [all_agent_ids[i] for i in sorted_indices]
    obs_sorted = np.array([obs_list[i] for i in sorted_indices], dtype=np.float32)
    reward_sorted = np.array([reward_list[i] for i in sorted_indices], dtype=np.float32)
    done_sorted = np.array([done_list[i] for i in sorted_indices], dtype=bool)

    return _LegacyBrainInfo(
        vector_observations=obs_sorted,
        rewards=reward_sorted,
        local_done=done_sorted,
        agents=agent_ids_sorted,
    )


class UnityEnvironmentAdapter:
    """
    Wraps mlagents_envs.UnityEnvironment to expose the legacy unityagents API.
    """

    def __init__(self, file_name: Optional[str] = None, **kwargs):
        if not _MLAGENTS_AVAILABLE:
            raise ImportError(
                "mlagents-envs is required. Install with: pip install mlagents-envs==0.28.0"
            )
        self._env = _UnityEnvironment(file_name=file_name, **kwargs)
        self._brain_names = list(self._env.behavior_specs.keys())
        self._brains: Dict[str, _LegacyBrain] = {}
        for name in self._brain_names:
            spec = self._env.behavior_specs[name]
            action_size = spec.action_spec.continuous_size + (
                sum(spec.action_spec.discrete_branches) if spec.action_spec.discrete_branches else 0
            )
            self._brains[name] = _LegacyBrain(vector_action_space_size=action_size)

    @property
    def brain_names(self) -> list:
        return self._brain_names

    @property
    def brains(self) -> Dict[str, _LegacyBrain]:
        return self._brains

    def reset(self, train_mode: bool = True, **kwargs) -> Dict[str, _LegacyBrainInfo]:
        self._env.reset()
        result = {}
        for name in self._brain_names:
            decision_steps, terminal_steps = self._env.get_steps(name)
            result[name] = _steps_to_brain_info(decision_steps, terminal_steps, name)
        return result

    def step(self, vector_action: np.ndarray, memory=None, text_action=None) -> Dict[str, _LegacyBrainInfo]:
        if len(self._brain_names) != 1:
            raise ValueError("Adapter assumes single behavior (brain)")
        behavior_name = self._brain_names[0]
        action = ActionTuple(continuous=np.asarray(vector_action, dtype=np.float32))
        self._env.set_actions(behavior_name, action)
        self._env.step()
        decision_steps, terminal_steps = self._env.get_steps(behavior_name)
        result = {behavior_name: _steps_to_brain_info(decision_steps, terminal_steps, behavior_name)}
        return result

    def close(self) -> None:
        self._env.close()


def UnityEnvironment(file_name: Optional[str] = None, **kwargs):
    """
    Returns a Unity environment exposing the legacy API.
    Prefers legacy unityagents if available; otherwise uses the adapter over mlagents-envs.
    """
    if _LEGACY_AVAILABLE and _LegacyUnityEnvironment is not None:
        return _LegacyUnityEnvironment(file_name=file_name, **kwargs)
    if _MLAGENTS_AVAILABLE:
        return UnityEnvironmentAdapter(file_name=file_name, **kwargs)
    raise ImportError(
        "No Unity environment backend available. "
        "Install mlagents-envs: pip install mlagents-envs==0.28.0"
    )
