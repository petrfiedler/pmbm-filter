from GaussianMixture import GaussianMixture


class Gaussian(GaussianMixture):
    def __init__(self, mean, covariance):
        super().__init__(mean, covariance, weight=1)
