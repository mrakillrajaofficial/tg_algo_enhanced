from types import MethodType

from config import settings
from agents.agent_rl_learning import RLFeedbackAgent as _RLFeedbackAgent


class RLFeedbackAgent(_RLFeedbackAgent):
    def __init__(self, model_dir: str | None = None):
        super().__init__(model_dir or settings.MODEL_DIR)
        self.q.q = self.q.table
        self.q.total_states = MethodType(lambda q: len(q.table), self.q)
        self.q.get = MethodType(lambda q, state: q.table[state], self.q)

    def replay_journal(self, journal_path: str):
        return self.learn_from_logs(journal_path)
