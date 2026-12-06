"""Lazy lifecycle for offline hybrid inference assets."""

from engine.bounded_inference import CPUScoutWorker
from engine.hybrid_exploration import Curation
from engine.local_review import LocalEncoder, LocalJudge


class HybridRuntime:
    def __init__(self, stack, slots, *, contributions=True):
        self.stack, self.slots = stack, slots
        self.scout = self.encoder = self.judge = None
        self.contributions = contributions

    def __call__(self, memory):
        if self.scout is None:
            self.encoder = LocalEncoder()
            self.judge = LocalJudge()
            self.scout = self.stack.enter_context(CPUScoutWorker(self.slots).running())
        return self.scout, Curation(self.encoder, self.judge, memory, contributions=self.contributions)
