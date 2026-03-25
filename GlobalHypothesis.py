from SingleTargetHypothesis import SingleTargetHypothesis


class GlobalHypothesis:
    """
    Represents a global hypothesis in the PMBM filter. A global hypothesis is a a selection of one
    single target hypothesis for each target.
    """

    def __init__(self, single_target_hypotheses: list[SingleTargetHypothesis] = None):
        if single_target_hypotheses is None:
            single_target_hypotheses = []
        self.single_target_hypotheses = single_target_hypotheses

    def __str__(self):
        return f"GlobalHypothesis({self.single_target_hypotheses})"

    def __repr__(self):
        return str(self)

    def __len__(self):
        return len(self.single_target_hypotheses)

    def __getitem__(self, key: int):
        return self.single_target_hypotheses[key]

    def __setitem__(self, key: int, value: SingleTargetHypothesis):
        self.single_target_hypotheses[key] = value

    def __iter__(self):
        return iter(self.single_target_hypotheses)

    def __eq__(self, other):
        if not isinstance(other, GlobalHypothesis):
            return False
        return self.single_target_hypotheses == other.single_target_hypotheses

    def __hash__(self):
        return hash(tuple(self.single_target_hypotheses))

    def append(self, single_target_hypothesis: SingleTargetHypothesis):
        self.single_target_hypotheses.append(single_target_hypothesis)

    @property
    def logweight(self):
        return sum([sth.logweight for sth in self.single_target_hypotheses])
