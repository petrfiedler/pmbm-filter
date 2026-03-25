from GaussianMixture import GaussianMixture
from StateSpaceModel import StateSpaceModel
import numpy as np


class Radar:
    def __init__(
        self,
        size: tuple[int, int],
        clutter_intensity_per_unit: float,
        model: StateSpaceModel,
        birth_intensity: GaussianMixture | None = None,
        survival_probability: float = 1.0,
        detection_probability: float = 1.0,
    ):
        """
        Initialize the radar.

        :param size: The size of the radar view.
        :param intensity_per_unit: The clutter intensity per unit area.
        :param birth_intensity: The intensity of the new targets birth.
        :param survival_probability: The probability of a target's survival.
        :param detection_probability: The probability of a target's detection.
        """
        self.size = size
        self.clutter_intensity_per_unit = clutter_intensity_per_unit
        self.model = model
        self.birth_intensity = birth_intensity
        self.survival_probability = survival_probability
        self.detection_probability = detection_probability
        self.targets: list[np.ndarray] = []  # state space
        self.target_trajectories: list[list[np.ndarray]] = []  # state space
        self.detected_targets: list[np.ndarray] = []  # measurement space
        self.clutter: list[np.ndarray] = []  # measurement space

    def __repr__(self):
        """
        Return a string representation of the Radar object.
        """
        return f"Radar(size={self.size}, \
            clutter_intensity_per_unit={self.clutter_intensity_per_unit}, \
            birth_intensity={self.birth_intensity}, \
            survival_probability={self.survival_probability}, \
            detection_probability={self.detection_probability})"

    def scan(self):
        """
        Perform one radar scan.
        """

        self.generate_clutter()
        self.evolve_targets()
        self.birth_targets()
        self.remove_out_of_bounds()
        self.detect_targets()

        all_measurements = self.clutter + self.detected_targets

        return all_measurements

    def generate_clutter(self):
        """
        Generate clutter.
        """
        self.clutter = []

        # sample the number of clutter points from a Poisson distribution
        area = self.size[0] * self.size[1]
        clutter_intensity = area * self.clutter_intensity_per_unit
        num_clutter = np.random.poisson(clutter_intensity)

        # sample the clutter points from a uniform distribution
        for _ in range(num_clutter):
            x = np.random.uniform(0, self.size[0])
            y = np.random.uniform(0, self.size[1])
            self.clutter.append(np.array([x, y]))

    def evolve_targets(self):
        """
        Evolve targets.
        """
        evolved_targets = []
        evolved_trajectories = []
        for target, trajectories in zip(self.targets, self.target_trajectories):
            target = self.model.evolve(target)
            trajectories.append(target)
            if np.random.rand() < self.survival_probability:
                evolved_targets.append(target)
                evolved_trajectories.append(trajectories.copy())
        self.targets = evolved_targets
        self.target_trajectories = evolved_trajectories

    def birth_targets(self):
        """
        Generate new targets.
        """
        if self.birth_intensity is None:
            return

        new_targets = self.birth_intensity.sample()
        self.targets += new_targets
        self.target_trajectories.extend([target] for target in new_targets)

    def remove_out_of_bounds(self):
        """
        Remove targets that are out of bounds.
        """
        new_targets = [
            target
            for target in self.targets
            if 0 <= target[0] < self.size[0] and 0 <= target[1] < self.size[1]
        ]

        new_trajectories = [
            trajectories
            for target, trajectories in zip(self.targets, self.target_trajectories)
            if 0 <= target[0] < self.size[0] and 0 <= target[1] < self.size[1]
        ]
        self.targets = new_targets
        self.target_trajectories = new_trajectories

    def detect_targets(self):
        detected_targets = []
        for target in self.targets:
            if np.random.rand() < self.detection_probability:
                measurement = self.model.measure(target)
                detected_targets.append(measurement)
        self.detected_targets = detected_targets
