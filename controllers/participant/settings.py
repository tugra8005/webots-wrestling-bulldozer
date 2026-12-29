"""Everything that can be set from outside, read from the environment in one place."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    debug: bool = False       # print decisions and state changes
    decider: str = 'llm'      # 'llm' or 'rules'
    explore: float = 0.0      # training games only: chance of trying a random action
    log: str = ''             # training games only: write every decision to <log>-<robot name>.jsonl
    seed: str = '0'           # for the random actions

    @classmethod
    def from_environment(cls, env=os.environ):
        return cls(debug=bool(env.get('WRESTLER_DEBUG')), decider=env.get('WRESTLER_DECIDER', 'llm'),
                   explore=float(env.get('WRESTLER_EXPLORE', 0)), log=env.get('WRESTLER_LOG', ''),
                   seed=env.get('WRESTLER_SEED', '0'))
