"""Agent evaluation: simulated tools, agent adapters, and scoring.

- ``environment``: the simulated tool environment (no network, no clock, no randomness)
- ``adapters``: the interface an agent implements, and two rule-based baselines
- ``scoring``: deterministic checks on what an agent did
- ``judging``: the separate, optional interface for subjective checks

Import from the submodules directly. This package file imports nothing so
that ``schema`` -> ``agent.environment`` -> ``evaluation`` stays cycle-free.
"""
