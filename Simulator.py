from PMBM import PMBM
from Radar import Radar
from StateSpaceModel import StateSpaceModel
from GaussianMixture import GaussianMixture
import numpy as np
import matplotlib.pyplot as plt
from celluloid import Camera
from CVM import CVM
from matplotlib.patches import Ellipse


def plot_cov_ellipse(mean, cov, n_std=3, **kwargs):
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    width = n_std * np.sqrt(eigenvalues[0])
    height = n_std * np.sqrt(eigenvalues[1])
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    return Ellipse(
        xy=mean, width=width, height=height, angle=angle, fill=False, **kwargs
    )


class Simulator:
    def __init__(
        self,
        size: tuple[int, int],
        clutter_intensity_per_unit: float,
        model: StateSpaceModel,
        birth_intensity: GaussianMixture = None,
        survival_probability: float = 1.0,
        detection_probability: float = 1.0,
        seed: int = None,
    ):
        """
        Initialize the simulator.

        :param size: The size of the radar view.
        :param intensity_per_unit: The clutter intensity per unit area.
        :param birth_intensity: The intensity of the new targets birth.
        :param survival_probability: The probability of a target's survival.
        :param detection_probability: The probability of a target's detection.
        """
        if seed is not None:
            np.random.seed(seed)

        self.radar = Radar(
            size=size,
            clutter_intensity_per_unit=clutter_intensity_per_unit,
            model=model,
            birth_intensity=birth_intensity,
            survival_probability=survival_probability,
            detection_probability=detection_probability,
        )

        self.pmbm = PMBM(
            model=model,
            birth_intensity=birth_intensity,
            survival_probability=survival_probability,
            detection_probability=detection_probability,
            clutter_intensity_per_unit=clutter_intensity_per_unit,
        )

        self.detected_targets_history: list[list[np.ndarray]] = []
        self.trajectories_history: list[list[list[np.ndarray]]] = []
        self.clutter_history: list[list[np.ndarray]] = []
        self.estimates_history: list[GaussianMixture] = []

    def step(self, wait_for_birth=False) -> bool:
        """
        Perform one simulation step.

        :returns: True if the history was saved (not waiting for birth).
        """
        measurements = self.radar.scan()
        if wait_for_birth and len(self.radar.targets) == 0:
            return False
        self.pmbm.step(measurements)
        self.detected_targets_history.append(self.radar.detected_targets)
        self.trajectories_history.append(self.radar.target_trajectories)
        self.clutter_history.append(self.radar.clutter)
        self.estimates_history.append(self.pmbm.get_estimates())
        return True

    def simulate(self, steps: int, wait_for_birth: bool = True):
        """
        Perform the simulation for a number of steps.

        :param steps: The number of steps to simulate.
        :param wait_for_birth: Start the simulation with the first born target."
        """
        while not self.step(wait_for_birth):
            continue

        for _ in range(steps - 1):
            self.step()

        self.animate(steps)

    def animate(self, steps: int):
        """
        Animate the simulation.
        """
        print("Animating...")
        camera = Camera(plt.figure(figsize=(10, 10)))

        # add phantom elements for the legend
        plt.scatter([], [], c="orange", s=50, label="Airport")
        plt.scatter([], [], c="green", s=50, label="Aircraft trajectories")
        plt.scatter([], [], c="lime", s=50, label="Target measurements")
        plt.scatter([], [], c="red", s=50, label="Estimates")
        plt.scatter([], [], c="blue", s=50, label="Non-target intensity components")
        plt.scatter([], [], c="lightgrey", s=50, marker="x", label="Clutter")
        plt.legend(loc="upper left")

        for i in range(steps):
            clutter = self.clutter_history[i]
            targets = self.detected_targets_history[i]
            estimates = self.estimates_history[i].means
            estimates_cov = self.estimates_history[i].covariances
            trajectories = self.trajectories_history[i]

            cov = self.radar.birth_intensity.covariances[0]
            mean = self.radar.birth_intensity.means[0]
            ellipse = plot_cov_ellipse(
                mean[:2],
                self.pmbm.model.H @ cov @ self.pmbm.model.H.T + self.pmbm.model.R,
                n_std=3,
                color="orange",
            )
            plt.gca().add_patch(ellipse)
            plt.scatter(mean[0], mean[1], c="orange", s=50, marker="+")

            for trajectory in trajectories:
                plt.plot(
                    [x[0] for x in trajectory[:-1]],
                    [x[1] for x in trajectory[:-1]],
                    c="green",
                    alpha=0.5,
                    linestyle="--",
                )

            plt.scatter(
                [x[0] for x in clutter],
                [x[1] for x in clutter],
                c="magenta",
                s=50,
                marker="x",
            )
            plt.scatter(
                [x[0] for x in targets], [x[1] for x in targets], c="lime", s=50
            )

            plt.scatter(
                [x[0] for x in estimates], [x[1] for x in estimates], c="red", s=5
            )
            for mean, cov in zip(estimates, estimates_cov):
                ellipse = plot_cov_ellipse(
                    mean[:2],
                    self.pmbm.model.H @ cov @ self.pmbm.model.H.T + self.pmbm.model.R,
                    n_std=3,
                    color="r",
                )
                plt.gca().add_patch(ellipse)

            plt.axhspan(0, self.radar.size[1], alpha=0)
            plt.axvspan(0, self.radar.size[0], alpha=0)
            plt.axis("equal")
            plt.tight_layout()

            camera.snap()
        ani = camera.animate(interval=300)
        ani_save = False
        if ani_save:
            ani.save("pmbm_simulation.gif")
        plt.show()


# simulate
np.random.seed(0)
np.set_printoptions(precision=4, suppress=True)

cvm = CVM(q=0.05, r=0.5)

birth_intensity = GaussianMixture(
    mean=[np.array([50, 50, 0, 0])], covariance=[np.diag([1, 1, 5, 5])], weight=[0.1]
)

simulator = Simulator(
    size=(100, 100),
    clutter_intensity_per_unit=0.00005,
    model=cvm,
    birth_intensity=birth_intensity,
    survival_probability=1,
    detection_probability=0.99,
)

simulator.simulate(4)
