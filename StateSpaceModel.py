import numpy as np


class StateSpaceModel:
    """
    Abstract class for a state space model.
    """

    def __repr__(self):
        """
        Return a string representation of the StateSpaceModelLinear object.
        """
        return "StateSpaceModel()"

    def evolve(self, x_old: np.ndarray) -> np.ndarray:
        """
        Evolve the state using the state equation.

        :param x_old: The old state.
        :return: The new state.
        """
        raise NotImplementedError()

    def measure(self, x: np.ndarray) -> np.ndarray:
        """
        Measure the state using the observation equation.

        :param x: The state.
        :return: The measurement.
        """
        raise NotImplementedError()

    def predict(self, x_old: np.ndarray) -> np.ndarray:
        """
        Predict the state using the state equation.

        :param x_old: The old state.
        :return: The predicted state.
        """
        raise NotImplementedError()

    def predict_covariance(self, P_old: np.ndarray) -> np.ndarray:
        """
        Calculate the covariance of the predicted state.

        :param P_old: The old covariance.
        :return: The prediction covariance.
        """
        raise NotImplementedError()

    def predict_measurement(self, x: np.ndarray) -> np.ndarray:
        """
        Predict the measurement using the observation equation.

        :param x: The state.
        :return: The predicted measurement.
        """
        raise NotImplementedError()

    def innovation_covariance(self, P: np.ndarray) -> np.ndarray:
        """
        Calculate the innovation covariance.

        :param P: The covariance.
        :return: The innovation covariance.
        """
        raise NotImplementedError()

    def kalman_gain(self, P: np.ndarray) -> np.ndarray:
        """
        Calculate the Kalman gain.

        :param P: The covariance.
        :return: The Kalman gain.
        """
        raise NotImplementedError()
