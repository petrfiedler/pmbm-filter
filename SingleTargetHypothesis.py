from BernoulliComponent import BernoulliComponent
import numpy as np


class SingleTargetHypothesis:
    """
    Represents a single hypothesis for a target in the PMBM filter.
    """

    def __init__(
        self,
        measurement_index: int,
        mean: np.ndarray,
        covariance: np.ndarray,
        logexistence: float,
        logweight: float,
    ):
        """
        Initializes a single-target hypothesis.

        :param measurement_index: Index of the measurement associated with this hypothesis, or None
            for missed detection.
        :param mean: The mean of the Gaussian in the Bernoulli component.
        :param covariance: The covariance of the Gaussian in the Bernoulli component.
        :param logexistence: The existence probability of the Bernoulli component in log form.
        :param logweight: The weight of the hypothesis in a log form.
        """
        self.measurement_index = measurement_index
        self.bernoulli_component = BernoulliComponent(mean, covariance, logexistence)
        self.logweight = logweight
        self.child_detection_hypotheses: list[SingleTargetHypothesis] = []
        self.child_misdetection_hypothesis: SingleTargetHypothesis = None

    def __repr__(self):
        measurement = (
            "Misdetection"
            if self.measurement_index is None
            else f"Measurement #{self.measurement_index}"
        )
        return (
            f"SingleTargetHypothesis({measurement}, "
            + f"bernoulli_component={self.bernoulli_component},"
            + f"logweight={self.logweight})"
        )

    def add_child_detection_hypothesis(
        self, child_hypothesis: "SingleTargetHypothesis"
    ):
        """
        Adds a child detection hypothesis to this hypothesis.

        :param child_hypothesis: The child hypothesis to add.
        """
        self.child_detection_hypotheses.append(child_hypothesis)

    def add_child_misdetection_hypothesis(
        self, child_hypothesis: "SingleTargetHypothesis"
    ):
        """
        Adds a child misdetection hypothesis to this hypothesis.

        :param child_hypothesis: The child hypothesis to add.
        """
        self.child_misdetection_hypothesis = child_hypothesis
