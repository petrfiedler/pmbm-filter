from StateSpaceModel import StateSpaceModel
from GaussianMixture import GaussianMixture
from Gaussian import Gaussian
from SingleTargetHypothesis import SingleTargetHypothesis
from GlobalHypothesis import GlobalHypothesis
import numpy as np
from scipy.spatial.distance import mahalanobis
from scipy.stats import multivariate_normal
from fastmurty.mhtdaClink import mhtda, allocateWorkvarsforDA, sparsifyByRow, sparse
from helpers import print_global_hypotheses


class PMBM:
    """
    Poisson Multi-Bernoulli Mixture Filter.
    """

    def __init__(
        self,
        model: StateSpaceModel,
        birth_intensity: GaussianMixture,
        survival_probability: float,
        detection_probability: float,
        clutter_intensity_per_unit: float,
        gate_size: float = 30,
        pruning_threshold: float = 0.001,
        merging_threshold: float = 3,
        max_gaussians: int = 100,
        max_hypotheses: int = 200,
        min_existence_probability: float = 0.5,
    ):
        """
        Initialize the Poisson Multi-Bernoulli Mixture Filter.

        :param model: The state space model.
        :param birth_intensity: The birth intensity.
        :param survival_probability: The probability of a target's survival.
        :param detection_probability: The probability of a target's detection.
        :param clutter_intensity_per_unit: The clutter intensity per unit volume.
        :param gate_size: The gate size for the measurements.
        :param pruning_threshold: The threshold for pruning the intensity.
        :param merging_threshold: The threshold for merging components.
        :param max_gaussians: The maximum number of Gaussians to keep in the intensity.
        :param max_hypotheses: The maximum number of hypotheses to keep.
        :param min_existence_probability: The minimum existence probability for getting estimates.
        """
        self.model = model
        self.birth_intensity = birth_intensity
        self.survival_probability = survival_probability
        self.logsurvival = np.log(survival_probability)
        self.detection_probability = detection_probability
        self.logdetection = np.log(detection_probability)
        self.clutter_intensity_per_unit = clutter_intensity_per_unit
        self.logclutter = np.log(clutter_intensity_per_unit)
        self.gate_size = gate_size
        self.pruning_threshold = pruning_threshold
        self.merging_threshold = merging_threshold
        self.max_gaussians = max_gaussians
        self.max_hypotheses = max_hypotheses
        self.min_existence_probability = min_existence_probability
        self.min_logexistence = np.log(min_existence_probability)

        self.poisson_component = GaussianMixture()

        # single target hypotheses for each target
        self.single_target_hypotheses: list[list[SingleTargetHypothesis]] = []

        # each global hypothesis contains a single target hypothesis for each target
        self.global_hypotheses: list[GlobalHypothesis] = []

        self.gated_measurement_idxs: set[int] = set()
        self.new_target_single_target_hypotheses: list[SingleTargetHypothesis] = []
        self.not_considered_new_target_hypotheses: list[SingleTargetHypothesis] = []

        self.best_global_hypothesis: GlobalHypothesis = None

        self.step_counter = 0

    @property
    def n_targets(self) -> int:
        """
        Get the number of targets.

        :returns int: The number of targets.
        """
        return len(self.single_target_hypotheses)

    def predict(self):
        """
        Do a PMBM prediction.
        """
        self.predict_poisson()
        self.predict_bernoulli()

    def predict_poisson(self):
        """
        Predict the Poisson component.
        """
        # update the existing gaussians using the model
        self.poisson_component.add_logweight(self.logsurvival)

        for i in range(len(self.poisson_component)):
            self.poisson_component.means[i] = self.model.predict(
                self.poisson_component.means[i]
            )
            self.poisson_component.covariances[i] = self.model.predict_covariance(
                self.poisson_component.covariances[i]
            )

        # add new gaussians from the birth intensity
        self.poisson_component += self.birth_intensity

    def predict_bernoulli(self):
        """
        Predict the Bernoulli components.
        """
        for target_hypotheses in self.single_target_hypotheses:
            for hypothesis in target_hypotheses:
                bernoulli_component = hypothesis.bernoulli_component
                bernoulli_component.logexistence += self.logsurvival
                bernoulli_component.mean = self.model.predict(bernoulli_component.mean)
                bernoulli_component.covariance = self.model.predict_covariance(
                    bernoulli_component.covariance
                )

    def update(self, measurements: list[np.ndarray]):
        """
        Update the prediction based on the measurements.

        :param measurements: Collection of cluttered measurements.
        """
        self.initialize_update()

        self.update_detected_before(measurements)
        self.update_first_time_detected(measurements)
        self.update_never_detected()

        self.update_global_hypotheses()

    def initialize_update(self):
        """
        Initialize the update step.
        """
        self.gated_measurement_idxs = set()
        self.new_target_single_target_hypotheses = list()
        self.not_considered_new_target_hypotheses = list()

    def update_detected_before(self, measurements: list[np.ndarray]):
        """
        Update the Bernoulli components of targets that were detected before.

        :param measurements: Collection of cluttered measurements.
        """
        for target_idx, target_hypotheses in enumerate(self.single_target_hypotheses):
            new_target_hypotheses: list[SingleTargetHypothesis] = []
            for hypothesis in target_hypotheses:
                # create a new misdetection hypothesis
                misdetection_hypothesis = self.create_misdetection_hypothesis(
                    hypothesis
                )
                hypothesis.add_child_misdetection_hypothesis(misdetection_hypothesis)
                new_target_hypotheses.append(misdetection_hypothesis)

                # create a new detection hypothesis for each measurement
                for measurement_idx, measurement in enumerate(measurements):
                    if not self.is_in_gate(
                        measurement, hypothesis.bernoulli_component.gaussian
                    ):
                        continue

                    self.gated_measurement_idxs.add(measurement_idx)

                    detection_hypothesis = self.create_detection_hypothesis(
                        measurement, hypothesis, measurement_idx
                    )
                    hypothesis.add_child_detection_hypothesis(detection_hypothesis)
                    new_target_hypotheses.append(detection_hypothesis)
            self.single_target_hypotheses[target_idx] = new_target_hypotheses

    def create_detection_hypothesis(
        self,
        measurement: np.ndarray,
        hypothesis: SingleTargetHypothesis,
        measurement_idx: int,
    ) -> SingleTargetHypothesis:
        """
        Create a detection hypothesis.

        :param measurement: The measurement.
        :param hypothesis: The previous hypothesis to create the hypothesis from.
        """
        gaussian = hypothesis.bernoulli_component.gaussian

        # calculate the density
        measurement_prediction = self.model.predict_measurement(gaussian.mean)
        innovation_covariance = self.model.innovation_covariance(gaussian.covariance)
        kalman_gain = self.model.kalman_gain(gaussian.covariance)
        innovation = measurement - measurement_prediction
        posterior_mean = gaussian.mean + kalman_gain @ innovation
        posterior_covariance = (
            gaussian.covariance - kalman_gain @ innovation_covariance @ kalman_gain.T
        )

        # calculate the hypothesis weight
        loglikelihood = multivariate_normal.logpdf(
            measurement,
            mean=measurement_prediction,
            cov=innovation_covariance,
        )
        hypothesis_logweight = (
            hypothesis.logweight
            + hypothesis.bernoulli_component.logexistence
            + self.logdetection
            + loglikelihood
        )

        # create the new hypothesis
        detection_hypothesis = SingleTargetHypothesis(
            measurement_index=measurement_idx,
            mean=posterior_mean,
            covariance=posterior_covariance,
            logexistence=0,
            logweight=hypothesis_logweight,
        )

        return detection_hypothesis

    def is_in_gate(self, measurement: np.ndarray, gaussian: Gaussian) -> bool:
        """
        Check if a measurement is within the gate of a Gaussian.

        :param measurement: The measurement.
        :param gaussian: The Gaussian in the state space.
        :returns bool: True if the measurement is within the gate, False otherwise.
        """
        mean = self.model.predict_measurement(gaussian.mean)
        covariance = self.model.innovation_covariance(gaussian.covariance)
        mahalanobis_distance = mahalanobis(measurement, mean, covariance)
        return mahalanobis_distance <= self.gate_size

    def create_misdetection_hypothesis(
        self, hypothesis: SingleTargetHypothesis
    ) -> SingleTargetHypothesis:
        """
        Create a misdetection hypothesis.

        :param hypothesis: The previous hypothesis to create the new hypothesis from.
        """
        bernoulli_component = hypothesis.bernoulli_component

        logexistence = bernoulli_component.logexistence
        lognondetection = np.log1p(-self.detection_probability)
        lognonexistence = np.log1p(-np.exp(logexistence))
        lognormalization = np.logaddexp(lognonexistence, logexistence + lognondetection)

        misdetection_logexistence = logexistence + lognondetection - lognormalization
        misdetection_logweight = hypothesis.logweight + lognormalization

        misdetection_hypothesis = SingleTargetHypothesis(
            measurement_index=None,
            mean=bernoulli_component.mean,
            covariance=bernoulli_component.covariance,
            logexistence=misdetection_logexistence,
            logweight=misdetection_logweight,
        )
        return misdetection_hypothesis

    def update_first_time_detected(self, measurements: list[np.ndarray]):
        """
        Create the components for targets that were detected for the first time.

        :param measurements: Collection of cluttered measurements.
        """
        for measurement_idx, measurement in enumerate(measurements):
            density = GaussianMixture()
            logexistence = 0
            for component in self.poisson_component:
                if not self.is_in_gate(measurement, component):
                    continue

                self.gated_measurement_idxs.add(measurement_idx)

                predicted_measurement = self.model.predict_measurement(component.mean)
                innovation_covariance = self.model.innovation_covariance(
                    component.covariance
                )
                loglikelihood = multivariate_normal.logpdf(
                    measurement, mean=predicted_measurement, cov=innovation_covariance
                )
                logweight = component.logweight + loglikelihood

                logexistence = np.logaddexp(logexistence, self.logdetection + logweight)

                kalman_gain = self.model.kalman_gain(component.covariance)
                innovation = measurement - predicted_measurement
                posterior_mean = component.mean + kalman_gain @ innovation
                posterior_covariance = (
                    component.covariance
                    - kalman_gain @ innovation_covariance @ kalman_gain.T
                )

                density += GaussianMixture(
                    mean=posterior_mean,
                    covariance=posterior_covariance,
                    logweight=logweight,
                )

            if len(density) == 0:
                continue

            hypothesis_logweight = np.logaddexp(logexistence, self.logclutter)
            logexistence -= hypothesis_logweight

            density = density.moment_match()
            new_hypothesis = SingleTargetHypothesis(
                measurement_index=measurement_idx,
                mean=density.mean,
                covariance=density.covariance,
                logexistence=logexistence,
                logweight=hypothesis_logweight,
            )
            self.single_target_hypotheses.append({new_hypothesis})
            self.new_target_single_target_hypotheses.append(new_hypothesis)

            # create a single target hypothesis for the case when the global hypothesis
            # does not consider it
            not_considered_hypothesis = SingleTargetHypothesis(
                measurement_index=None,
                mean=density.mean,
                covariance=density.covariance,
                logexistence=-np.inf,
                logweight=0,
            )
            self.not_considered_new_target_hypotheses.append(not_considered_hypothesis)

    def update_never_detected(self):
        """
        Update the components that were never detected (the Poisson component).
        """
        lognondetection = np.log1p(-self.detection_probability)
        self.poisson_component.add_logweight(lognondetection)

    def update_global_hypotheses(self):
        """
        Update global hypotheses.
        """
        new_hypotheses = []

        # first hypothesis
        if len(self.global_hypotheses) == 0 and len(self.single_target_hypotheses) > 0:
            new_hypotheses = self.create_first_global_hypothesis()

        # subsequent hypotheses
        elif len(self.single_target_hypotheses) > 0:
            new_hypotheses = self.create_subsequent_global_hypotheses()

        self.global_hypotheses = new_hypotheses

    def create_first_global_hypothesis(self) -> list[GlobalHypothesis]:
        """
        Create the first global hypothesis.

        :returns: Set with the new hypothesis.
        """
        # The first global hypothesis arises when new targets are created from measurements meeting
        # a Poisson component and there were no single target hypotheses before.
        # Each measurement creates one target - one possible data association.
        new_hypothesis = GlobalHypothesis(
            [
                list(target_hypotheses)[0]  # one element in the set
                for target_hypotheses in self.single_target_hypotheses
            ]
        )
        return [new_hypothesis]

    def create_subsequent_global_hypotheses(self) -> list[GlobalHypothesis]:
        """
        Create the subsequent global hypotheses from the previous ones.
        :returns: Set of the new hypotheses.
        """
        new_hypotheses = []

        # get quick access to cost matrix rows by measurement index
        self.matrix_row_idx = {
            measurement_idx: row_idx
            for row_idx, measurement_idx in enumerate(self.gated_measurement_idxs)
        }

        new_hypotheses = []
        for old_global_hypothesis in self.global_hypotheses:
            # get associations using Murty's algorithm
            cost_matrix, hypothesis_matrix = self.create_cost_matrix(
                old_global_hypothesis
            )
            max_solutions = int(
                np.ceil(self.max_hypotheses * np.exp(old_global_hypothesis.logweight))
            )
            association_solutions = self.get_association_solutions(
                cost_matrix, max_solutions
            )

            # form the new global hypothesis for each association solution
            for associations in association_solutions:
                new_hypothesis = [None] * cost_matrix.shape[1]

                # add selected single target hypotheses
                for association in associations:
                    measurement_idx = association[0]
                    target_idx = association[1]
                    new_hypothesis[target_idx] = hypothesis_matrix[measurement_idx][
                        target_idx
                    ]

                # add misdetections and not considered potential targets
                for target_idx, single_target_hypothesis in enumerate(new_hypothesis):
                    if single_target_hypothesis is not None:
                        continue

                    # old targets
                    if target_idx < len(old_global_hypothesis):
                        single_target_hypothesis = old_global_hypothesis[
                            target_idx
                        ].child_misdetection_hypothesis

                    # new targets
                    else:
                        new_target_idx = target_idx - len(old_global_hypothesis)
                        single_target_hypothesis = (
                            self.not_considered_new_target_hypotheses[new_target_idx]
                        )

                    new_hypothesis[target_idx] = single_target_hypothesis

                new_hypotheses.append(GlobalHypothesis(new_hypothesis))

        return new_hypotheses

    def create_cost_matrix(
        self, old_global_hypothesis: GlobalHypothesis
    ) -> tuple[np.ndarray, list[list[SingleTargetHypothesis]]]:
        """
        Create the cost matrix for data association from a previous global hypothesis.

        :param old_global_hypothesis: A previous global hypothesis.
        :returns cost_matrix: The cost matrix.
        :returns hypothesis_matrix: Matrix with single target hypotheses corresponding to the cost
            matrix.
        """
        # initialize the matrix shape:
        # rows: gated measurements
        # columns: old targets + new targets
        n_old_targets = len(old_global_hypothesis)
        n_new_targets = len(self.new_target_single_target_hypotheses)
        n_measurements = len(self.gated_measurement_idxs)
        cost_matrix = np.full((n_measurements, n_old_targets + n_new_targets), np.inf)
        hypothesis_matrix = [
            [None] * (n_old_targets + n_new_targets) for _ in range(n_measurements)
        ]
        max_cost = -np.inf

        # fill the old target cost submatrix
        for column_idx, old_st_hypothesis in enumerate(old_global_hypothesis):
            misdetection_logweight = (
                old_st_hypothesis.child_misdetection_hypothesis.logweight
            )
            for (
                child_detection_hypothesis
            ) in old_st_hypothesis.child_detection_hypotheses:
                row_idx = self.matrix_row_idx[
                    child_detection_hypothesis.measurement_index
                ]
                cost = -(child_detection_hypothesis.logweight - misdetection_logweight)
                cost_matrix[row_idx][column_idx] = cost
                if cost > max_cost:
                    max_cost = cost
                hypothesis_matrix[row_idx][column_idx] = child_detection_hypothesis

        # fill the new target cost submatrix
        for column_idx_offset, new_target_st_hypothesis in enumerate(
            self.new_target_single_target_hypotheses
        ):
            column_idx = n_old_targets + column_idx_offset
            row_idx = self.matrix_row_idx[new_target_st_hypothesis.measurement_index]
            cost = -new_target_st_hypothesis.logweight
            cost_matrix[row_idx][column_idx] = cost
            if cost > max_cost:
                max_cost = cost
            hypothesis_matrix[row_idx][column_idx] = new_target_st_hypothesis

        print()
        print("Cost matrix:")
        print(cost_matrix)

        # alter the cost matrix so that murty does not leave a row without association
        # subtract the n_rows-multiple of the highest cost so not selecting anything (which has
        # the cost of 0) is more expensive than selecting the worst case (disregarding infs)
        cost_matrix -= n_measurements * max_cost

        return cost_matrix, hypothesis_matrix

    def get_association_solutions(
        self, cost_matrix: np.ndarray, nsolutions: int
    ) -> list[list[tuple[int, int]]]:
        """
        Get the associations from the cost matrix.

        :param cost_matrix: The cost matrix.
        :param nsolutions: The max number of lowest-cost associations to return.
        :returns list[list[tuple[int, int]]]: List of possible associations.
        """
        # prepare the cost matrix for Murty
        nrows, ncolumns = cost_matrix.shape
        cost_matrix_sparse = sparsifyByRow(cost_matrix, ncolumns)
        cost_matrix_to_use = cost_matrix_sparse if sparse else cost_matrix

        # use the whole matrix
        row_priors = np.ones((1, nrows), dtype=np.bool_)
        col_priors = np.ones((1, ncolumns), dtype=np.bool_)

        # do not use weights
        row_prior_weights = np.zeros(1)
        col_prior_weights = np.zeros(1)

        # allocate output arrays
        out_costs = np.zeros(nsolutions)
        out_associations = np.zeros((nsolutions, nrows + ncolumns, 2), dtype=np.int32)
        workvars = allocateWorkvarsforDA(nrows, ncolumns, nsolutions)

        # run Murty
        mhtda(
            cost_matrix_to_use,
            row_priors,
            row_prior_weights,
            col_priors,
            col_prior_weights,
            out_associations,
            out_costs,
            workvars,
        )

        # extract the associations
        associations = []

        for solution in range(nsolutions):
            association = []

            # get valid association pairs, i.e. non-negative indices
            for row_idx, column_idx in out_associations[solution]:
                if row_idx >= 0 and column_idx >= 0:
                    association.append((row_idx, column_idx))

            # every measurement should have an association
            if len(association) != nrows:
                break

            associations.append(association)

        return associations

    def step(self, measurements: list[np.ndarray]):
        """
        Perform one PMBM filter step.

        :param measurements: Collection of cluttered measurements.
        """
        self.step_counter += 1
        print()
        print("================")
        print(f"   STEP no. {self.step_counter}")
        print("================")

        self.predict()
        self.update(measurements)
        self.get_best_global_hypothesis()

        print()
        print("Measurements:")
        for meas_idx, measurement in enumerate(measurements):
            gated = "(Gated)" if meas_idx in self.gated_measurement_idxs else ""
            print(f"  #{meas_idx}: {measurement} {gated}")

        print()
        print_global_hypotheses(self.global_hypotheses)

        print()
        print("Single target hypotheses:")
        for target_idx, target_hypotheses in enumerate(self.single_target_hypotheses):
            print(f"  Target {target_idx}:")
            for hypothesis in target_hypotheses:
                measurement_label = (
                    f"#{hypothesis.measurement_index}"
                    if hypothesis.measurement_index is not None
                    else "Misdetection"
                )
                print(f"    {measurement_label}, logweight: {hypothesis.logweight:.4f}")

        print()
        print("New target single target hypotheses:")
        for target_idx, hypothesis in enumerate(
            self.new_target_single_target_hypotheses
        ):
            print(f"  New Target {target_idx}:")
            print(
                f"    #{hypothesis.measurement_index}, logweight: {hypothesis.logweight:.4f}"
            )

    def get_estimates(self) -> GaussianMixture:
        """
        Get the estimates.

        :returns GaussianMixture: The estimates.
        """
        estimates = GaussianMixture()
        for single_target_hypothesis in self.best_global_hypothesis:
            bernoulli_component = single_target_hypothesis.bernoulli_component
            if bernoulli_component.logexistence < self.min_logexistence:
                continue

            estimates += GaussianMixture(
                mean=bernoulli_component.mean,
                covariance=bernoulli_component.covariance,
                logweight=bernoulli_component.logexistence,
            )

        return estimates

    def get_best_global_hypothesis(self):
        """
        Get the best global hypothesis.
        """
        if len(self.global_hypotheses) > 0:
            best_global_hypothesis = max(
                self.global_hypotheses, key=lambda x: x.logweight
            )
        else:
            best_global_hypothesis = []
        self.best_global_hypothesis = best_global_hypothesis
