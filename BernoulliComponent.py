from Gaussian import Gaussian


class BernoulliComponent:
    def __init__(self, mean, covariance, logexistence):
        self.gaussian = Gaussian(mean, covariance)
        self.logexistence = logexistence

    def __repr__(self):
        return (
            f"BernoulliComponent({self.gaussian}, "
            + f"logexistence={self.logexistence})"
        )

    @property
    def mean(self):
        return self.gaussian.mean

    @mean.setter
    def mean(self, value):
        self.gaussian.mean = value

    @property
    def covariance(self):
        return self.gaussian.covariance

    @covariance.setter
    def covariance(self, value):
        self.gaussian.covariance = value
