from numpy import (array, unravel_index, nditer, linalg, random, subtract, max,
                   power, exp, zeros, ones, arange, outer, meshgrid, dot,
                   logical_and, mean, cov, argsort, linspace, float64,
                   einsum, prod, nan, sqrt, hstack, diff, argmin, multiply,
                   nanmean, nansum, tile, array_equal, isclose, maximum,
                   zeros_like, where, newaxis, absolute, finfo, isfinite)
from numpy.linalg import norm
from collections import defaultdict, Counter
from warnings import warn
from sys import stdout
from time import time
from datetime import timedelta
import pickle
import os

# for unit tests
from numpy import errstate
from numpy.testing import assert_almost_equal, assert_array_almost_equal
from numpy.testing import assert_array_equal
import unittest

"""
    Minimalistic implementation of the Self Organizing Maps (SOM).
"""


def _build_iteration_indexes(data_len, num_iterations,
                             verbose=False, random_generator=None,
                             use_epochs=False):
    """Returns an iterable with the indexes of the samples
    to pick at each iteration of the training.

    If random_generator is not None, it must be an instance
    of numpy.random.RandomState and it will be used
    to randomize the order of the samples."""
    if use_epochs:
        iterations_per_epoch = arange(data_len)
        if random_generator:
            random_generator.shuffle(iterations_per_epoch)
        iterations = tile(iterations_per_epoch, num_iterations)
    else:
        iterations = arange(num_iterations) % data_len
        if random_generator:
            random_generator.shuffle(iterations)
    if verbose:
        return _wrap_index__in_verbose(iterations)
    else:
        return iterations


def _wrap_index__in_verbose(iterations):
    """Yields the values in iterations printing the status on the stdout."""
    m = len(iterations)
    digits = len(str(m))
    progress = '\r [ {s:{d}} / {m} ] {s:3.0f}% - ? it/s'
    progress = progress.format(m=m, d=digits, s=0)
    stdout.write(progress)
    beginning = time()
    stdout.write(progress)
    for i, it in enumerate(iterations):
        yield it
        sec_left = ((m-i+1) * (time() - beginning)) / (i+1)
        time_left = str(timedelta(seconds=sec_left))[:7]
        progress = '\r [ {i:{d}} / {m} ]'.format(i=i+1, d=digits, m=m)
        progress += ' {p:3.0f}%'.format(p=100*(i+1)/m)
        progress += ' - {time_left} left '.format(time_left=time_left)
        stdout.write(progress)


def fast_norm(x):
    """Returns norm-2 of a 1-D numpy array.
    """
    return sqrt(dot(x, x.T))


try:
    from numba import njit

    # coverage.py traces Python bytecode, but @njit compiles this
    # function to native machine code via LLVM — the Python tracer
    # never sees its execution, so lines always appear uncovered.
    @njit
    def _batch_offline_iteration_numba(  # pragma: no cover
            data, weights, xx, yy,
            neigx, neigy, sigma,
            neighborhood_type,
            distance_type):
        """Compute one batch offline iteration using Numba.

        Processes all samples to find BMUs and accumulate neighborhood-
        weighted contributions. Returns the numerator and denominator
        arrays used for the batch weight update.

        Parameters
        ----------
        data : ndarray, shape (n_samples, n_features)
        weights : ndarray, shape (n_x, n_y, n_features)
        xx : ndarray, shape (n_y, n_x) - meshgrid for x coordinates
        yy : ndarray, shape (n_y, n_x) - meshgrid for y coordinates
        neigx : ndarray, shape (n_x,) - x indices
        neigy : ndarray, shape (n_y,) - y indices
        sigma : float - neighborhood spread
        neighborhood_type : int
            0=gaussian, 1=mexican_hat, 2=bubble, 3=triangle
        distance_type : int
            0=euclidean, 1=cosine, 2=manhattan, 3=chebyshev

        Returns
        -------
        numerator : ndarray, shape (n_x, n_y, n_features)
        denominator : ndarray, shape (n_x, n_y)
        """
        n_x, n_y, n_features = weights.shape
        n_samples = data.shape[0]
        numerator = zeros((n_x, n_y, n_features))
        denominator = zeros((n_x, n_y))
        xx_T = xx.T
        yy_T = yy.T

        for s in range(n_samples):
            sample = data[s]

            # --- Find BMU (winner neuron) ---
            min_dist = float64(1e308)
            bmu_x = 0
            bmu_y = 0
            for i in range(n_x):
                for j in range(n_y):
                    if distance_type == 0:  # euclidean
                        d = 0.0
                        for f in range(n_features):
                            d += (sample[f] - weights[i, j, f]) ** 2
                        d = sqrt(d)
                    elif distance_type == 1:  # cosine
                        dot_sw = 0.0
                        norm_w = 0.0
                        norm_s = 0.0
                        for f in range(n_features):
                            dot_sw += weights[i, j, f] * sample[f]
                            norm_w += weights[i, j, f] ** 2
                            norm_s += sample[f] ** 2
                        d = 1.0 - dot_sw / (sqrt(norm_w) *
                                            sqrt(norm_s) + 1e-8)
                    elif distance_type == 2:  # manhattan
                        d = 0.0
                        for f in range(n_features):
                            diff_val = sample[f] - weights[i, j, f]
                            if diff_val < 0:
                                d -= diff_val
                            else:
                                d += diff_val
                    else:  # chebyshev
                        d = 0.0
                        for f in range(n_features):
                            diff_val = abs(sample[f] - weights[i, j, f])
                            if diff_val > d:
                                d = diff_val

                    if d < min_dist:
                        min_dist = d
                        bmu_x = i
                        bmu_y = j

            # --- Compute neighborhood ---
            if neighborhood_type == 0:  # gaussian
                d2 = 2.0 * sigma * sigma
                cx = xx_T[bmu_x, bmu_y]
                cy = yy_T[bmu_x, bmu_y]
                for i in range(n_x):
                    for j in range(n_y):
                        ax = exp(-(xx[j, i] - cx) ** 2 / d2)
                        ay = exp(-(yy[j, i] - cy) ** 2 / d2)
                        g_val = ax * ay
                        denominator[i, j] += g_val
                        for f in range(n_features):
                            numerator[i, j, f] += g_val * sample[f]
            elif neighborhood_type == 1:  # mexican_hat
                d2 = 2.0 * sigma * sigma
                cx = xx_T[bmu_x, bmu_y]
                cy = yy_T[bmu_x, bmu_y]
                for i in range(n_x):
                    for j in range(n_y):
                        p = ((xx[j, i] - cx) ** 2 +
                             (yy[j, i] - cy) ** 2)
                        g_val = exp(-p / d2) * (1.0 - 2.0 / d2 * p)
                        denominator[i, j] += g_val
                        for f in range(n_features):
                            numerator[i, j, f] += g_val * sample[f]
            elif neighborhood_type == 2:  # bubble
                for i in range(n_x):
                    if neigx[i] > bmu_x - sigma and \
                       neigx[i] < bmu_x + sigma:
                        for j in range(n_y):
                            if neigy[j] > bmu_y - sigma and \
                               neigy[j] < bmu_y + sigma:
                                denominator[i, j] += 1.0
                                for f in range(n_features):
                                    numerator[i, j, f] += sample[f]
            else:  # triangle
                for i in range(n_x):
                    tx = (-abs(bmu_x - neigx[i])) + sigma
                    if tx < 0.0:
                        tx = 0.0
                    for j in range(n_y):
                        ty = (-abs(bmu_y - neigy[j])) + sigma
                        if ty < 0.0:
                            ty = 0.0
                        g_val = tx * ty
                        if g_val > 0.0:
                            denominator[i, j] += g_val
                            for f in range(n_features):
                                numerator[i, j, f] += g_val * sample[f]

        return numerator, denominator

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


class MiniSom(object):
    Y_HEX_CONV_FACTOR = (3.0 / 2.0) / sqrt(3)

    def __init__(self, x, y, input_len, sigma=1, learning_rate=0.5,
                 decay_function='asymptotic_decay',
                 neighborhood_function='gaussian', topology='rectangular',
                 activation_distance='euclidean', random_seed=None,
                 sigma_decay_function='asymptotic_decay'):
        """Initializes a Self Organizing Maps.

        A rule of thumb to set the size of the grid for a dimensionality
        reduction task is that it should contain 5*sqrt(N) neurons
        where N is the number of samples in the dataset to analyze.

        E.g. if your dataset has 150 samples, 5*sqrt(150) = 61.23
        hence a map 8-by-8 should perform well.

        Parameters
        ----------
        x : int
            x dimension of the SOM.

        y : int
            y dimension of the SOM.

        input_len : int
            Number of the elements of the vectors in input.

        sigma : float, optional (default=1)
            Spread of the neighborhood function.

            Needs to be adequate to the dimensions of the map
            and the neighborhood function. In some cases it
            helps to set sigma as sqrt(x^2 +y^2).

        learning_rate : float, optional (default=0.5)
            Initial learning rate.

            Adequate values are dependent on the data used for training.

            By default, at the iteration t, we have:
                learning_rate(t) = learning_rate / (1 + t * (100 / max_iter))

        decay_function : string or callable, optional
        (default='asymptotic_decay')
            Function that reduces learning_rate at each iteration.
            Possible values: 'inverse_decay_to_zero', 'linear_decay_to_zero',
                             'asymptotic_decay' or callable

            If a custom decay function using a callable
            it will need to to take in input
            three parameters in the following order:

            1. learning rate
            2. current iteration
            3. maximum number of iterations allowed

            Note that if a lambda function is used to define the decay
            MiniSom will not be pickable anymore.

        neighborhood_function : string, optional (default='gaussian')
            Function that weights the neighborhood of a position in the map.
            Possible values: 'gaussian', 'mexican_hat', 'bubble', 'triangle'

        topology : string, optional (default='rectangular')
            Topology of the map.
            Possible values: 'rectangular', 'hexagonal'

        activation_distance : string, callable optional (default='euclidean')
            Distance used to activate the map.
            Possible values: 'euclidean', 'cosine', 'manhattan', 'chebyshev'

            Example of callable that can be passed:

            def euclidean(x, w):
                return linalg.norm(subtract(x, w), axis=-1)

        random_seed : int, optional (default=None)
            Random seed to use.

        sigma_decay_function : string, optional
        (default='asymptotic_decay')
            Function that reduces sigma at each iteration.
            Possible values: 'inverse_decay_to_one', 'linear_decay_to_one',
                             'asymptotic_decay'

            The default function is:
                sigma(t) = sigma / (1 + (t * (sigma - 1) / max_iter))
        """
        if sigma > sqrt(x*x + y*y):
            warn('Warning: sigma might be too high ' +
                 'for the dimension of the map.')

        self._random_generator = random.RandomState(random_seed)

        self._learning_rate = learning_rate
        self._sigma = sigma
        self._input_len = input_len
        # random initialization
        self._weights = self._random_generator.rand(x, y, input_len)*2-1
        self._weights /= linalg.norm(self._weights, axis=-1, keepdims=True)

        self._activation_map = zeros((x, y))
        self._neigx = arange(x)
        self._neigy = arange(y)  # used to evaluate the neighborhood function

        if topology not in ['hexagonal', 'rectangular']:
            msg = '%s not supported only hexagonal and rectangular available'
            raise ValueError(msg % topology)
        self.topology = topology
        self._xx, self._yy = meshgrid(self._neigx, self._neigy)
        self._xx = self._xx.astype(float)
        self._yy = self._yy.astype(float)
        if topology == 'hexagonal':
            self._xx[::-2] -= 0.5
            self._yy *= self.Y_HEX_CONV_FACTOR
            if neighborhood_function in ['triangle']:
                warn('triangle neighborhood function does not ' +
                     'take in account hexagonal topology')

        lr_decay_functions = {
            'inverse_decay_to_zero': self._inverse_decay_to_zero,
            'linear_decay_to_zero': self._linear_decay_to_zero,
            'asymptotic_decay': self._asymptotic_decay}

        if isinstance(decay_function, str):
            if decay_function not in lr_decay_functions:
                msg = '%s not supported. Functions available: %s'
                raise ValueError(msg % (decay_function,
                                        ', '.join(lr_decay_functions.keys())))

            self._learning_rate_decay_function = \
                lr_decay_functions[decay_function]
        elif callable(decay_function):
            self._learning_rate_decay_function = decay_function

        sig_decay_functions = {
            'inverse_decay_to_one': self._inverse_decay_to_one,
            'linear_decay_to_one': self._linear_decay_to_one,
            'asymptotic_decay': self._asymptotic_decay}

        if sigma_decay_function not in sig_decay_functions:
            msg = '%s not supported. Functions available: %s'
            raise ValueError(msg % (sigma_decay_function,
                                    ', '.join(sig_decay_functions.keys())))

        self._sigma_decay_function = sig_decay_functions[sigma_decay_function]

        neig_functions = {'gaussian': self._gaussian,
                          'mexican_hat': self._mexican_hat,
                          'bubble': self._bubble,
                          'triangle': self._triangle}

        if neighborhood_function not in neig_functions:
            msg = '%s not supported. Functions available: %s'
            raise ValueError(msg % (neighborhood_function,
                                    ', '.join(neig_functions.keys())))

        if neighborhood_function in ['triangle',
                                     'bubble'] and (divmod(sigma, 1)[1] != 0
                                                    or sigma < 1):
            warn('sigma should be an integer >=1 when triangle or bubble' +
                 'are used as neighborhood function')

        self.neighborhood = neig_functions[neighborhood_function]

        distance_functions = {'euclidean': self._euclidean_distance,
                              'cosine': self._cosine_distance,
                              'manhattan': self._manhattan_distance,
                              'chebyshev': self._chebyshev_distance}

        if isinstance(activation_distance, str):
            if activation_distance not in distance_functions:
                msg = '%s not supported. Distances available: %s'
                raise ValueError(msg % (activation_distance,
                                        ', '.join(distance_functions.keys())))

            self._activation_distance = distance_functions[activation_distance]
        elif callable(activation_distance):
            self._activation_distance = activation_distance

    def get_weights(self):
        """Returns the weights of the neural network."""
        return self._weights

    def get_euclidean_coordinates(self):
        """Returns the position of the neurons on an euclidean
        plane that reflects the chosen topology in two meshgrids xx and yy.
        Neuron with map coordinates (1, 4) has coordinate (xx[1, 4], yy[1, 4])
        in the euclidean plane.

        Only useful if the topology chosen is not rectangular.
        """
        return self._xx.T, self._yy.T

    def convert_map_to_euclidean(self, xy):
        """Converts map coordinates into euclidean coordinates
        that reflects the chosen topology.

        Only useful if the topology chosen is not rectangular.
        """
        return self._xx.T[xy], self._yy.T[xy]

    def _activate(self, x):
        """Updates matrix activation_map, in this matrix
           the element i,j is the response of the neuron i,j to x."""
        self._activation_map = self._activation_distance(x, self._weights)

    def activate(self, x):
        """Returns the activation map to x."""
        self._activate(x)
        return self._activation_map

    def _inverse_decay_to_zero(self, learning_rate, t, max_iter):
        """Decay function of the learning process that asymptotically
        approaches zero.
        """
        C = max_iter / 100.0
        return learning_rate * C / (C + t)

    def _linear_decay_to_zero(self, learning_rate, t, max_iter):
        """Decay function of the learning process that linearly
        decreases to zero.
        """
        return learning_rate * (1 - t / max_iter)

    def _inverse_decay_to_one(self, sigma, t, max_iter):
        """Decay function of sigma that asymptotically approaches one.
        """
        C = (sigma - 1) / max_iter
        return sigma / (1 + (t * C))

    def _linear_decay_to_one(self, sigma, t, max_iter):
        """Decay function of sigma that linearly decreases
        to one.
        """
        return sigma + (t * (1 - sigma) / max_iter)

    def _asymptotic_decay(self, dynamic_parameter, t, max_iter):
        """Decay function of the learning process
        and sigma that decays these values asymptotically to 1/3
        of their original values.
        """
        return dynamic_parameter / (1 + t / (max_iter / 2))

    def _gaussian(self, c, sigma):
        """Returns a Gaussian centered in c."""
        d = 2*sigma*sigma
        ax = exp(-power(self._xx-self._xx.T[c], 2)/d)
        ay = exp(-power(self._yy-self._yy.T[c], 2)/d)
        return (ax * ay).T  # the external product gives a matrix

    def _mexican_hat(self, c, sigma):
        """Mexican hat centered in c."""
        p = power(self._xx-self._xx.T[c], 2) + power(self._yy-self._yy.T[c], 2)
        d = 2*sigma*sigma
        return (exp(-p/d)*(1-2/d*p)).T

    def _bubble(self, c, sigma):
        """Constant function centered in c with spread sigma.
        sigma should be an odd value.
        """
        ax = logical_and(self._neigx > c[0]-sigma,
                         self._neigx < c[0]+sigma)
        ay = logical_and(self._neigy > c[1]-sigma,
                         self._neigy < c[1]+sigma)
        return outer(ax, ay)*1.

    def _triangle(self, c, sigma):
        """Triangular function centered in c with spread sigma."""
        triangle_x = (-abs(c[0] - self._neigx)) + sigma
        triangle_y = (-abs(c[1] - self._neigy)) + sigma
        triangle_x[triangle_x < 0] = 0.
        triangle_y[triangle_y < 0] = 0.
        return outer(triangle_x, triangle_y)

    def _cosine_distance(self, x, w):
        num = (w * x).sum(axis=2)
        denum = multiply(linalg.norm(w, axis=2), linalg.norm(x))
        return 1 - num / (denum+1e-8)

    def _euclidean_distance(self, x, w):
        return linalg.norm(subtract(x, w), axis=-1)

    def _manhattan_distance(self, x, w):
        return linalg.norm(subtract(x, w), ord=1, axis=-1)

    def _chebyshev_distance(self, x, w):
        return max(absolute(subtract(x, w)), axis=-1)

    def _check_iteration_number(self, num_iteration):
        if num_iteration < 1:
            raise ValueError('num_iteration must be > 1')

    def _check_input_len(self, data):
        """Checks that the data in input is of the correct shape."""
        data_len = len(data[0])
        if self._input_len != data_len:
            msg = 'Received %d features, expected %d.' % (data_len,
                                                          self._input_len)
            raise ValueError(msg)

    def winner(self, x):
        """Computes the coordinates of the winning neuron for the sample x."""
        self._activate(x)
        return unravel_index(self._activation_map.argmin(),
                             self._activation_map.shape)

    def update(self, x, win, t, max_iteration):
        """Updates the weights of the neurons.

        Parameters
        ----------
        x : np.array
            Current pattern to learn.
        win : tuple
            Position of the winning neuron for x (array or tuple).
        t : int
            rate of decay for sigma and learning rate
        max_iteration : int
            If use_epochs is True:
                Number of epochs the SOM will be trained for
            If use_epochs is False:
                Maximum number of iterations (one iteration per sample).
        """
        eta = self._learning_rate_decay_function(self._learning_rate,
                                                 t, max_iteration)
        sig = self._sigma_decay_function(self._sigma, t, max_iteration)
        # improves the performances
        g = self.neighborhood(win, sig)*eta
        # w_new = eta * neighborhood_function * (x-w)
        self._weights += einsum('ij, ijk->ijk', g, x-self._weights)

    def quantization(self, data):
        """Assigns a code book (weights vector of the winning neuron)
        to each sample in data."""
        self._check_input_len(data)
        winners_coords = argmin(self._distance_from_weights(data), axis=1)
        return self._weights[unravel_index(winners_coords,
                                           self._weights.shape[:2])]

    def random_weights_init(self, data):
        """Initializes the weights of the SOM
        picking random samples from data."""
        self._check_input_len(data)
        it = nditer(self._activation_map, flags=['multi_index'])
        while not it.finished:
            rand_i = self._random_generator.randint(len(data))
            self._weights[it.multi_index] = data[rand_i]
            it.iternext()

    def pca_weights_init(self, data):
        """Initializes the weights to span the first two principal components.

        The data must contain at least two samples and two features.

        This initialization doesn't depend on random processes and
        makes the training process converge faster.

        It is strongly reccomended to normalize the data before initializing
        the weights and use the same normalization for the training data.
        """
        if self._input_len == 1:
            msg = 'The data needs at least 2 features for pca initialization'
            raise ValueError(msg)
        if len(data) < 2:
            msg = 'The data needs at least 2 samples for pca initialization'
            raise ValueError(msg)
        self._check_input_len(data)
        if len(self._neigx) == 1 or len(self._neigy) == 1:
            msg = 'PCA initialization inappropriate:' + \
                  'One of the dimensions of the map is 1.'
            warn(msg)
        cov_mat = cov(data, rowvar=False)
        # covariance matrix is symmetric
        # eigh is faster and guarantees real eigenvalues
        eigvals, eigvecs = linalg.eigh(cov_mat)

        # eigh returns eigenvalues in ascending order (smallest → largest)
        # reverse the order so that the first elements correspond,
        # to the components explaining the largest variance
        order = argsort(eigvals)[::-1]

        # eigenvectors of the largest eigenvalues
        pc1 = eigvecs[:, order[0]]
        pc2 = eigvecs[:, order[1]]

        data_mean = mean(data, axis=0)

        # initialize weights along the plane spanned by the
        # first two principal components centered at the data mean
        for i, c1 in enumerate(linspace(-1, 1, len(self._neigx))):
            for j, c2 in enumerate(linspace(-1, 1, len(self._neigy))):
                self._weights[i, j] = data_mean + c1 * pc1 + c2 * pc2

    def _check_fixed_points(self, fixed_points, data):
        for k in fixed_points.keys():
            if not isinstance(k, int):
                raise TypeError(f'fixed points indexes must ' +
                                'be integers.')
            if k >= len(data) or k < 0:
                raise ValueError(f'an index of a fixed point ' +
                                 'cannot be grater than len(data)' +
                                 ' or less than 0.')
            if fixed_points[k][0] >= self._weights.shape[0] or \
               fixed_points[k][1] >= self._weights.shape[1]:
                raise ValueError(f'coordinates for fixed point' +
                                 ' are out of boundaries.')
            if fixed_points[k][0] < 0 or \
               fixed_points[k][1] < 0:
                raise ValueError(f'coordinates cannot be negative.')

    def train(self, data, num_iteration,
              random_order=False, verbose=False,
              use_epochs=False, fixed_points=None):
        """Trains the SOM.

        Parameters
        ----------
        data : np.array or list
            Data matrix.

        num_iteration : int
            If use_epochs is False, the weights will be
            updated num_iteration times. Otherwise they will be updated
            len(data)*num_iteration times.

        random_order : bool (default=False)
            If True, samples are picked in random order.
            Otherwise the samples are picked sequentially.

        verbose : bool (default=False)
            If True the status of the training will be
            printed each time the weights are updated.

        use_epochs : bool (default=False)
            If True the SOM will be trained for num_iteration epochs.
            In one epoch the weights are updated len(data) times and
            the learning rate is constat throughout a single epoch.

        fixed_points : dict (default=None)
            A dictionary k : (c_1, c_2), that will force the
            training algorithm to use the neuron with coordinates
            (c_1, c_2) as winner for the sample k instead of
            the best matching unit.
        """
        self._check_iteration_number(num_iteration)
        self._check_input_len(data)
        random_generator = None
        if random_order:
            random_generator = self._random_generator
        iterations = _build_iteration_indexes(len(data), num_iteration,
                                              verbose, random_generator,
                                              use_epochs)
        if use_epochs:
            def get_decay_rate(iteration_index, data_len):
                return int(iteration_index / data_len)
        else:
            def get_decay_rate(iteration_index, data_len):
                return int(iteration_index)

        if fixed_points:
            self._check_fixed_points(fixed_points, data)
        else:
            fixed_points = {}

        for t, iteration in enumerate(iterations):
            decay_rate = get_decay_rate(t, len(data))
            self.update(data[iteration],
                        fixed_points.get(iteration,
                                         self.winner(data[iteration])),
                        decay_rate, num_iteration)
        if verbose:
            print('\n quantization error:', self.quantization_error(data))

    def train_random(self, data, num_iteration, verbose=False):
        """Trains the SOM picking samples at random from data.

        Parameters
        ----------
        data : np.array or list
            Data matrix.

        num_iteration : int
            Maximum number of iterations (one iteration per sample).

        verbose : bool (default=False)
            If True the status of the training
            will be printed at each time the weights are updated.
        """
        self.train(data, num_iteration, random_order=True, verbose=verbose)

    def train_batch(self, data, num_iteration, verbose=False):
        """Trains the SOM using all the vectors in data sequentially.

        Parameters
        ----------
        data : np.array or list
            Data matrix.

        num_iteration : int
            Maximum number of iterations (one iteration per sample).

        verbose : bool (default=False)
            If True the status of the training
            will be printed at each time the weights are updated.
        """
        self.train(data, num_iteration, random_order=False, verbose=verbose)

    def train_batch_offline(self, data, num_iteration, verbose=False):
        """
        Implementation of the batch training algorithm described in
        Essentials of the Self-Organizing Map, Kohonen, 2013.

        This algorithm changes the weights once per iteration after
        considering all the data.

        Parameters
        ----------
        data : np.array or list
            Data matrix with samples in rows and features in columns.
        num_iteration : int
            Maximum number of iterations.
        verbose : bool (default=False)
            If True, the quantization error is printed at each iteration.
        """
        self._check_iteration_number(num_iteration)
        self._check_input_len(data)
        iterations = range(num_iteration)
        if verbose:
            iterations = _wrap_index__in_verbose(iterations)

        for iteration in iterations:
            learning_rate = self._learning_rate_decay_function(
                                                 self._learning_rate,
                                                 iteration,
                                                 num_iteration)
            sigma = self._sigma_decay_function(self._sigma,
                                               iteration,
                                               num_iteration)

            # Initialize accumulators
            numerator = zeros_like(self._weights)
            denominator = zeros((self._weights.shape[0],
                                 self._weights.shape[1]))

            # Process all samples
            for sample in data:
                bmu = self.winner(sample)
                g = self.neighborhood(bmu, sigma)
                # Vectorized accumulation
                g_expanded = g[:, :, newaxis]
                numerator += g_expanded * sample
                denominator += g

            # Batch update with safety check
            denominator_safe = where(denominator[:, :, newaxis] > 0,
                                     denominator[:, :, newaxis],
                                     1.0)

            # Weighted average update
            new_weights = numerator / denominator_safe

            # Only update neurons that had contributions
            mask = denominator > 0
            self._weights[mask] = (1 - learning_rate) * self._weights[mask] + \
                learning_rate * new_weights[mask]

        if verbose:
            print(f'Quantization Error: {self.quantization_error(data):.4f}')

    def train_batch_offline_fast(self, data, num_iteration, verbose=False):
        """Numba-accelerated version of the batch training algorithm
        described in Essentials of the Self-Organizing Map, Kohonen, 2013.

        Requires the ``numba`` package to be installed. The inner loop
        over samples is compiled to native code via ``numba.njit``,
        which can provide significant speedups on large datasets.

        The first call will be slower due to JIT compilation; subsequent
        calls reuse the compiled code.

        Only built-in neighborhood functions (``gaussian``,
        ``mexican_hat``, ``bubble``, ``triangle``) and activation
        distances (``euclidean``, ``cosine``, ``manhattan``,
        ``chebyshev``) are supported.

        Parameters
        ----------
        data : np.array or list
            Data matrix with samples in rows and features in columns.
        num_iteration : int
            Maximum number of iterations.
        verbose : bool (default=False)
            If True, the quantization error is printed at each iteration.
        """
        if not _NUMBA_AVAILABLE:
            raise ImportError(
                'numba is required for train_batch_offline_fast. '
                'Install it with: pip install numba')

        self._check_iteration_number(num_iteration)
        self._check_input_len(data)
        data = array(data, dtype=float64)

        neighborhood_map = {
            '_gaussian': 0, '_mexican_hat': 1,
            '_bubble': 2, '_triangle': 3}
        distance_map = {
            '_euclidean_distance': 0, '_cosine_distance': 1,
            '_manhattan_distance': 2, '_chebyshev_distance': 3}

        neigh_name = getattr(self.neighborhood, '__name__', '')
        if neigh_name not in neighborhood_map:
            raise ValueError(
                'train_batch_offline_fast only supports built-in '
                'neighborhood functions: gaussian, mexican_hat, '
                'bubble, triangle')
        neighborhood_type = neighborhood_map[neigh_name]

        dist_name = getattr(self._activation_distance, '__name__', '')
        if dist_name not in distance_map:
            raise ValueError(
                'train_batch_offline_fast only supports built-in '
                'activation distances: euclidean, cosine, '
                'manhattan, chebyshev')
        distance_type = distance_map[dist_name]

        iterations = range(num_iteration)
        if verbose:
            iterations = _wrap_index__in_verbose(iterations)

        for iteration in iterations:
            learning_rate = self._learning_rate_decay_function(
                                                 self._learning_rate,
                                                 iteration,
                                                 num_iteration)
            sigma = self._sigma_decay_function(self._sigma,
                                               iteration,
                                               num_iteration)

            numerator, denominator = _batch_offline_iteration_numba(
                data, self._weights,
                self._xx, self._yy,
                self._neigx.astype(float64),
                self._neigy.astype(float64),
                sigma, neighborhood_type, distance_type)

            denominator_safe = where(denominator[:, :, newaxis] > 0,
                                     denominator[:, :, newaxis],
                                     1.0)
            new_weights = numerator / denominator_safe
            mask = denominator > 0
            self._weights[mask] = \
                (1 - learning_rate) * self._weights[mask] + \
                learning_rate * new_weights[mask]

        if verbose:
            print(f'Quantization Error: {self.quantization_error(data):.4f}')

    def distance_map(self, scaling='sum'):
        """Returns the distance map of the weights.
        If scaling is 'sum' (default), each cell is the normalised sum of
        the distances between a neuron and its neighbours. Note that this
        method uses the euclidean distance.

        Parameters
        ----------
        scaling : string (default='sum')
            If set to 'mean', each cell will be the normalized
            by the average of the distances of the neighbours.
            If set to 'sum', the normalization is done
            by the sum of the distances.
        """

        if scaling not in ['sum', 'mean']:
            raise ValueError(f'scaling should be either "sum" or "mean" ('
                             f'"{scaling}" not valid)')

        um = nan * zeros((self._weights.shape[0],
                          self._weights.shape[1],
                          8))  # 2 spots more for hexagonal topology

        ii = [[0, -1, -1, -1, 0, 1, 1, 1]]*2
        jj = [[-1, -1, 0, 1, 1, 1, 0, -1]]*2

        if self.topology == 'hexagonal':
            ii = [[1, 1, 1, 0, -1, 0], [0, 1, 0, -1, -1, -1]]
            jj = [[1, 0, -1, -1, 0, 1], [1, 0, -1, -1, 0, 1]]

        for x in range(self._weights.shape[0]):
            for y in range(self._weights.shape[1]):
                w_2 = self._weights[x, y]
                # only used on hexagonal topology, True for the rows
                # shifted by half a cell in _xx (counted from the last row)
                e = (self._weights.shape[1] - 1 - y) % 2 == 0
                for k, (i, j) in enumerate(zip(ii[e], jj[e])):
                    if (x+i >= 0 and x+i < self._weights.shape[0] and
                            y+j >= 0 and y+j < self._weights.shape[1]):
                        w_1 = self._weights[x+i, y+j]
                        um[x, y, k] = fast_norm(w_2-w_1)

        if scaling == 'mean':
            um = nanmean(um, axis=2)
        if scaling == 'sum':
            um = nansum(um, axis=2)

        um_max = um.max()
        if um_max == 0:
            return um
        return um/um_max

    def activation_response(self, data):
        """
            Returns a matrix where the element i,j is the number of times
            that the neuron i,j have been winner.
        """
        self._check_input_len(data)
        a = zeros((self._weights.shape[0], self._weights.shape[1]))
        for x in data:
            a[self.winner(x)] += 1
        return a

    def _distance_from_weights(self, data):
        """Returns a matrix d where d[i,j] is the distance between
        data[i] and the j-th weight, measured with the activation distance.

        Integer samples are converted to floating point before computing
        Euclidean distances to avoid overflow when squaring the input.
        """
        if self._activation_distance != self._euclidean_distance:
            return array([self._activation_distance(x, self._weights).ravel()
                          for x in array(data)])
        input_data = array(data, dtype=float64)
        weights_flat = self._weights.reshape(-1, self._weights.shape[2])
        weights_flat = weights_flat.astype(float64, copy=False)
        if len(weights_flat) == 0:
            return zeros((len(input_data), 0))

        metric_data, metric_weights = input_data, weights_flat
        weights_sq = einsum('ij,ij->i', weights_flat, weights_flat)
        # Remove a common offset when it substantially reduces the norms.
        center = mean(weights_flat, axis=0)
        centered_weights = weights_flat - center
        centered_sq = einsum('ij,ij->i', centered_weights, centered_weights)
        if centered_sq.max() < weights_sq.max() / 4:
            metric_data, metric_weights = input_data - center, centered_weights
            weights_sq = centered_sq

        data_sq = einsum('ij,ij->i', metric_data, metric_data)
        distances_sq = dot(metric_data, metric_weights.T)
        distances_sq *= -2
        distances_sq += data_sq[:, newaxis]
        distances_sq += weights_sq

        # Recompute pairs where subtracting the dot product from the squared
        # norms could lose half the significant digits. Bound the temporary
        # mask so a large batch never needs a 3D difference.
        precision = finfo(float64)
        rounding_terms = input_data.shape[1] + 3
        roundoff = 2 * rounding_terms * precision.eps
        relative_precision = sqrt(precision.eps)
        # Products below the normal range also incur absolute rounding error.
        underflow_error = 4 * rounding_terms * precision.smallest_subnormal
        data_bound = roundoff * data_sq + underflow_error
        weight_bound = roundoff * weights_sq
        rows_per_block = 65536 // len(weights_flat) or 1
        for start in range(0, len(input_data), rows_per_block):
            stop = start + rows_per_block
            block = distances_sq[start:stop]
            bound = data_bound[start:stop, newaxis] + weight_bound
            uncertain = block < bound / relative_precision
            # A non-finite Gram result can also hide the nearest neighbours
            # when selecting candidates, so recompute that entire row.
            uncertain |= ~isfinite(block).all(axis=1)[:, newaxis]
            if len(weights_flat) > 1:
                # Distance bounds that overlap can change the winner or the
                # two nearest neighbours even when neither distance is zero.
                upper = block + bound
                rows = arange(len(block))
                nearest = upper.argmin(axis=1)
                lowest_upper = upper[rows, nearest]
                upper[rows, nearest] = float('inf')
                second_upper = upper.min(axis=1)
                lower = subtract(block, bound, out=upper)
                could_win = lower <= lowest_upper[:, newaxis]
                could_be_top_two = lower <= second_upper[:, newaxis]
                ambiguous = ((could_win.sum(axis=1) > 1) |
                             (could_be_top_two.sum(axis=1) > 2))
                uncertain |= could_be_top_two & ambiguous[:, newaxis]
            for row in where(uncertain.any(axis=1))[0]:
                mask = uncertain[row]
                difference = weights_flat[mask]
                difference -= input_data[start + row]
                # Square and sum in the same order as the activation norm.
                difference *= difference
                block[row, mask] = difference.sum(axis=1)

        maximum(0, distances_sq, out=distances_sq)
        return sqrt(distances_sq, out=distances_sq)

    def quantization_error(self, data):
        """Returns the quantization error computed as the average
        distance between each input sample and its best matching unit."""
        self._check_input_len(data)
        return norm(data-self.quantization(data), axis=1).mean()

    def distortion_measure(self, data):
        """Returns the distortion measure computed as
           sum_i, sum_c (neighborhood(c, sigma) * || d_i - w_c ||^2
        """
        distortion = 0
        for d in data:
            distances = norm(d - self.get_weights(), axis=2)
            distortion += multiply(self.neighborhood(self.winner(d),
                                                     self._sigma),
                                   distances**2).sum()
        return distortion

    def topographic_error(self, data):
        """Returns the topographic error computed by finding
        the best-matching and second-best-matching neuron in the map
        for each input and then evaluating the positions.

        A sample for which these two nodes are not adjacent counts as
        an error. The topographic error is given by the
        the total number of errors divided by the total of samples.

        If the topographic error is 0, no error occurred.
        If 1, the topology was not preserved for any of the samples."""
        self._check_input_len(data)
        total_neurons = prod(self._activation_map.shape)
        if total_neurons == 1:
            warn('The topographic error is not defined for a 1-by-1 map.')
            return nan
        if self.topology == 'hexagonal':
            return self._topographic_error_hexagonal(data)
        else:
            return self._topographic_error_rectangular(data)

    def _topographic_error_hexagonal(self, data):
        """Return the topographic error for hexagonal grid"""
        b2mu_inds = argsort(self._distance_from_weights(data), axis=1)[:, :2]
        b2mu_coords = [[self._get_euclidean_coordinates_from_index(bmu[0]),
                        self._get_euclidean_coordinates_from_index(bmu[1])]
                       for bmu in b2mu_inds]
        b2mu_coords = array(b2mu_coords)
        b2mu_neighbors = [isclose(1, norm(bmu1 - bmu2))
                          for bmu1, bmu2 in b2mu_coords]
        te = 1 - mean(b2mu_neighbors)
        return te

    def _topographic_error_rectangular(self, data):
        """Return the topographic error for rectangular grid"""
        t = 1.42
        # b2mu: best 2 matching units
        b2mu_inds = argsort(self._distance_from_weights(data), axis=1)[:, :2]
        b2my_xy = unravel_index(b2mu_inds, self._weights.shape[:2])
        b2mu_x, b2mu_y = b2my_xy[0], b2my_xy[1]
        dxdy = hstack([diff(b2mu_x), diff(b2mu_y)])
        distance = norm(dxdy, axis=1)
        return (distance > t).mean()

    def _get_euclidean_coordinates_from_index(self, index):
        """Returns the Euclidean coordinated of a neuron using its
        index as the input"""
        if index < 0:
            return (-1, -1)
        y = self._weights.shape[1]
        coords = self.convert_map_to_euclidean((int(index/y), index % y))
        return coords

    def win_map(self, data, return_indices=False):
        """Returns a dictionary wm where wm[(i,j)] is a list with:
        - all the patterns that have been mapped to the position (i,j),
          if return_indices=False (default)
        - all indices of the elements that have been mapped to the
          position (i,j) if return_indices=True"""
        self._check_input_len(data)
        winmap = defaultdict(list)
        for i, x in enumerate(data):
            winmap[self.winner(x)].append(i if return_indices else x)
        return winmap

    def labels_map(self, data, labels):
        """Returns a dictionary wm where wm[(i,j)] is a dictionary
        that contains the number of samples from a given label
        that have been mapped in position i,j.

        Parameters
        ----------
        data : np.array or list
            Data matrix.

        label : np.array or list
            Labels for each sample in data.
        """
        self._check_input_len(data)
        if not len(data) == len(labels):
            raise ValueError('data and labels must have the same length.')
        winmap = defaultdict(list)
        for x, l in zip(data, labels):
            winmap[self.winner(x)].append(l)
        for position in winmap:
            winmap[position] = Counter(winmap[position])
        return winmap


class TestMinisom(unittest.TestCase):
    def setUp(self):
        self.som = MiniSom(5, 5, 1)
        for i in range(5):
            for j in range(5):
                # checking weights normalization
                assert_almost_equal(1.0, linalg.norm(self.som._weights[i, j]))
        self.som._weights = zeros((5, 5, 1))  # fake weights
        self.som._weights[2, 3] = 5.0
        self.som._weights[1, 1] = 2.0
        self.hex_som = MiniSom(5, 5, 1, topology='hexagonal')
        for i in range(5):
            for j in range(5):
                # checking weights normalization
                assert_almost_equal(1.0, linalg.norm(
                    self.hex_som._weights[i, j]))
        self.hex_som._weights = zeros((5, 5, 1))  # fake weights

    def test_inverse_decay_to_zero_function(self):
        C = 3 / 100
        assert self.som._inverse_decay_to_zero(1, 2, 3) == 1 * C / (C + 2)

    def test_linear_decay_to_zero_function(self):
        assert self.som._linear_decay_to_zero(1, 2, 3) == 1 * (1 - 2 / 3)

    def test_inverse_decay_to_one_function(self):
        C = (1 - 1) / 3
        assert self.som._inverse_decay_to_one(1, 2, 3) == 1 / (1 + (2 * C))

    def test_linear_decay_to_one_function(self):
        assert self.som._linear_decay_to_one(1, 2, 3) == 1 + (2 * (1 - 1) / 3)

    def test_asymptotic_decay_function(self):
        assert self.som._asymptotic_decay(1, 2, 3) == 1 / (1 + 2 / (3 / 2))

    def test_fast_norm(self):
        assert fast_norm(array([1, 3])) == sqrt(1+9)

    def test_euclidean_distance(self):
        x = zeros((1, 2))
        w = ones((2, 2, 2))
        d = self.som._euclidean_distance(x, w)
        assert_array_almost_equal(d, [[1.41421356, 1.41421356],
                                      [1.41421356, 1.41421356]])

    def test_cosine_distance(self):
        x = zeros((1, 2))
        w = ones((2, 2, 2))
        d = self.som._cosine_distance(x, w)
        assert_array_almost_equal(d, [[1., 1.],
                                      [1., 1.]])

    def test_manhattan_distance(self):
        x = zeros((1, 2))
        w = ones((2, 2, 2))
        d = self.som._manhattan_distance(x, w)
        assert_array_almost_equal(d, [[2., 2.],
                                      [2., 2.]])

    def test_chebyshev_distance(self):
        x = array([1, 3])
        w = ones((2, 2, 2))
        d = self.som._chebyshev_distance(x, w)
        assert_array_almost_equal(d, [[2., 2.],
                                      [2., 2.]])
        # the largest difference in absolute value, also when x < w
        w = ones((2, 2, 2)) * 5
        d = self.som._chebyshev_distance(x, w)
        assert_array_almost_equal(d, [[4., 4.],
                                      [4., 4.]])

    def test_chebyshev_winner(self):
        som = MiniSom(1, 2, 2, activation_distance='chebyshev')
        som._weights = array([[[.1, .1], [10., 10.]]])
        assert som.winner(array([0., 0.])) == (0, 0)

    def test_check_input_len(self):
        with self.assertRaises(ValueError):
            self.som.train_batch([[1, 2]], 1)

        with self.assertRaises(ValueError):
            self.som.random_weights_init(array([[1, 2]]))

        with self.assertRaises(ValueError):
            self.som._check_input_len(array([[1, 2]]))

        self.som._check_input_len(array([[1]]))
        self.som._check_input_len([[1]])

    def test_unavailable_neigh_function(self):
        with self.assertRaises(ValueError):
            MiniSom(5, 5, 1, neighborhood_function='boooom')

    def test_unavailable_distance_function(self):
        with self.assertRaises(ValueError):
            MiniSom(5, 5, 1, activation_distance='ridethewave')

    def test_gaussian(self):
        bell = self.som._gaussian((2, 2), 1)
        assert bell.max() == 1.0
        assert bell.argmax() == 12  # unravel(12) = (2,2)

    def test_mexican_hat(self):
        bell = self.som._mexican_hat((2, 2), 1)
        assert bell.max() == 1.0
        assert bell.argmax() == 12  # unravel(12) = (2,2)

    def test_bubble(self):
        bubble = self.som._bubble((2, 2), 1)
        assert bubble[2, 2] == 1
        assert sum(sum(bubble)) == 1

    def test_triangle(self):
        bubble = self.som._triangle((2, 2), 1)
        assert bubble[2, 2] == 1
        assert sum(sum(bubble)) == 1

    def test_win_map(self):
        winners = self.som.win_map([[5.0], [2.0]])
        assert winners[(2, 3)][0] == [5.0]
        assert winners[(1, 1)][0] == [2.0]

    def test_win_map_indices(self):
        winners = self.som.win_map([[5.0], [2.0]], return_indices=True)
        assert winners[(2, 3)] == [0]
        assert winners[(1, 1)] == [1]

    def test_labels_map(self):
        labels_map = self.som.labels_map([[5.0], [2.0]], ['a', 'b'])
        assert labels_map[(2, 3)]['a'] == 1
        assert labels_map[(1, 1)]['b'] == 1
        with self.assertRaises(ValueError):
            self.som.labels_map([[5.0]], ['a', 'b'])

    def test_activation_reponse(self):
        response = self.som.activation_response([[5.0], [2.0]])
        assert response[2, 3] == 1
        assert response[1, 1] == 1

    def test_activate(self):
        assert self.som.activate(5.0).argmin() == 13.0  # unravel(13) = (2,3)

    def test_distance_from_weights(self):
        data = arange(-5, 5).reshape(-1, 1)
        weights = self.som._weights.reshape(-1, self.som._weights.shape[2])
        distances = self.som._distance_from_weights(data)
        for i in range(len(data)):
            for j in range(len(weights)):
                assert (distances[i][j] == norm(data[i] - weights[j]))

    def test_distance_from_weights_uint8(self):
        som = MiniSom(1, 2, 1, random_seed=1)
        som._weights = array([[[16.], [32.]]])
        data = array([[16], [32]], dtype='uint8')
        assert_array_equal(som._distance_from_weights(data),
                           [[0., 16.], [16., 0.]])

    def test_batch_euclidean_distance_with_large_offsets(self):
        som = MiniSom(1, 4, 2, random_seed=1)
        origin = array([1.e9, -1.e9])
        som._weights[0, 0] = 0.
        som._weights[0, 1:] = origin + array([[0., 0.], [3., 0.], [1., 0.]])
        weights_before = som._weights.copy()
        data = origin + array([[1., 0.], [3., 0.], [1., 2.]])
        expected = [som.activate(sample).ravel().copy() for sample in data]
        assert_array_almost_equal(som._distance_from_weights(data), expected)
        assert_array_equal(som.quantization(data),
                           [som._weights[som.winner(x)] for x in data])
        assert som.quantization_error(data[:2]) == 0.

        batch = zeros((20000, 2))
        batch[-len(data):] = data
        assert_array_almost_equal(
            som._distance_from_weights(batch)[-len(data):], expected)
        assert_array_equal(som._weights, weights_before)

    def test_batch_euclidean_ranks_nearly_equal_nonzero_distances(self):
        som = MiniSom(1, 5, 2, random_seed=1)
        offset = 1.e8
        som._weights = array([[[0., 0.], [offset, 0.],
                               [offset + 2., 0.], [offset + 1., 0.],
                               [offset + 13., 0.]]])
        sample = array([offset + .6, 10.])
        assert som.winner(sample) == (0, 3)
        assert_array_equal(som.quantization([sample]), [[offset + 1., 0.]])
        assert som.topographic_error([sample]) == 1.
        assert_array_almost_equal(som._distance_from_weights([sample]),
                                  [som.activate(sample).ravel()])

    def test_batch_euclidean_recovers_from_overflow(self):
        som = MiniSom(1, 4, 1, random_seed=1)
        data = array([[0.], [1.e200], [-1.e200], [1.e199]])
        som._weights[0] = data

        # Some nonzero distances are too large to square in float64.
        with errstate(over='ignore', invalid='ignore'):
            expected = [som.activate(sample).ravel() for sample in data]
            assert_array_equal(som._distance_from_weights(data), expected)
            assert_array_equal(som.quantization(data), data)
            assert som.quantization_error(data) == 0.

    def test_batch_euclidean_matches_activation_rounding_for_near_ties(self):
        som = MiniSom(1, 2, 3, random_seed=1)
        som._weights[0] = [[.6, .1, 1.2], [1.2, .6, .10000000000000002]]
        sample = zeros(3)
        assert_array_equal(som._distance_from_weights([sample])[0],
                           som.activate(sample).ravel())
        assert_array_equal(som.quantization([sample]),
                           [som._weights[som.winner(sample)]])

    def test_batch_euclidean_recovers_from_underflow(self):
        som = MiniSom(1, 2, 1, random_seed=1)
        scale = 1.e-162
        som._weights[0, :, 0] = [scale, 2 * scale]
        sample = array([3 * scale])
        assert_array_equal(som._distance_from_weights([sample])[0],
                           som.activate(sample).ravel())
        assert_array_equal(som.quantization([sample]),
                           [som._weights[som.winner(sample)]])

    def test_quantization_error(self):
        assert self.som.quantization_error([[5], [2]]) == 0.0
        assert self.som.quantization_error([[4], [1]]) == 1.0

    def test_topographic_error(self):
        # 5 will have bmu_1 in (2,3) and bmu_2 in (2, 4)
        # which are in the same neighborhood
        self.som._weights[2, 4] = 6.0
        # 15 will have bmu_1 in (4, 4) and bmu_2 in (0, 0)
        # which are not in the same neighborhood
        self.som._weights[4, 4] = 15.0
        self.som._weights[0, 0] = 14.
        assert self.som.topographic_error([[5]]) == 0.0
        assert self.som.topographic_error([[15]]) == 1.0

    def test_topographic_error_with_large_offsets(self):
        som = MiniSom(1, 3, 1, random_seed=1)
        som._weights = 1.e9 + array([[[0.], [3.], [1.]]])
        # The two closest neurons are at opposite ends of the map.
        assert som.topographic_error([[1.e9 + 1.]]) == 1.

    def test_hexagonal_topographic_error(self):
        # 15 will have bmu_1 in (4, 4) and bmu_2 in (0, 0)
        # which are not in the same neighborhood
        self.hex_som._weights[4, 4] = 15.0
        self.hex_som._weights[0, 0] = 14.

        # 10 bmu_1 and bmu_2 of 10 are in the same neighborhood
        self.hex_som._weights[2, 2] = 10.0
        self.hex_som._weights[2, 3] = 9.0

        assert self.hex_som.topographic_error([[10]]) == 0.0
        assert self.hex_som.topographic_error([[15]]) == 1.0

    def test_quantization(self):
        q = self.som.quantization(array([[4], [2]]))
        assert q[0] == 5.0
        assert q[1] == 2.0

    def test_quantization_uses_activation_distance(self):
        # with cosine distance the best matching unit of [1, 0] is [10, 0],
        # while the euclidean one is [0, 1]
        som = MiniSom(1, 2, 2, activation_distance='cosine')
        som._weights = array([[[0., 1.], [10., 0.]]])
        x = array([[1., 0.]])
        assert som.winner(x[0]) == (0, 1)
        assert_array_equal(som.quantization(x), [[10., 0.]])
        assert_array_equal(som._distance_from_weights(x),
                           [som.activate(x[0]).ravel()])

    def test_topographic_error_uses_activation_distance(self):
        # the two closest neurons in cosine distance are adjacent,
        # the two closest in euclidean distance are not
        som = MiniSom(1, 4, 2, activation_distance='cosine')
        som._weights = array([[[0., 1.], [10., 0.], [10., 1.], [0., 1.1]]])
        assert som.topographic_error(array([[1., 0.]])) == 0.0

    def test_distortion_measure(self):
        # test that doesn't use vectorization
        test_data = array([[4], [2]])
        r = 0
        for d in test_data:
            for i in self.som._neigx:
                for j in self.som._neigy:
                    w = self.som.get_weights()[i, j]
                    h = self.som.neighborhood(self.som.winner(d),
                                              self.som._sigma)[i, j]
                    r += h * norm(d - w)**2
        assert_array_almost_equal(r, self.som.distortion_measure(test_data))

        # handwritten test
        som = MiniSom(2, 1, 2, random_seed=1)
        som._weights = array([[[0.,  1.]], [[1., 0.]]])
        test_data = array([[1., 0.], [0., 1.]])
        h1 = som.neighborhood(som.winner(test_data[0]), som._sigma)
        h2 = som.neighborhood(som.winner(test_data[1]), som._sigma)
        r = h1[0][0] * 2 + h1[1][0] * 0
        r += h2[0][0] * 0 + h2[1][0] * 2
        assert_array_almost_equal(r, som.distortion_measure(test_data))

    def test_random_seed(self):
        som1 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som2 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        # same initialization
        assert_array_almost_equal(som1._weights, som2._weights)
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        som1 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som1.train_random(data, 10)
        som2 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som2.train_random(data, 10)
        # same state after training
        assert_array_almost_equal(som1._weights, som2._weights)

    def test_train_batch(self):
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1]])
        q1 = som.quantization_error(data)
        som.train(data, 10)
        assert q1 > som.quantization_error(data)

        data = array([[1, 5], [6, 7]])
        q1 = som.quantization_error(data)
        som.train_batch(data, 10, verbose=True)
        assert q1 > som.quantization_error(data)

    def test_train_random(self):
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1]])
        q1 = som.quantization_error(data)
        som.train(data, 10, random_order=True)
        assert q1 > som.quantization_error(data)

        data = array([[1, 5], [6, 7]])
        q1 = som.quantization_error(data)
        som.train_random(data, 10, verbose=True)
        assert q1 > som.quantization_error(data)

    def test_train_use_epochs(self):
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1]])
        q1 = som.quantization_error(data)
        som.train(data, 10, use_epochs=True)
        assert q1 > som.quantization_error(data)

    def test_train_fixed_points(self):
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1]])
        som.train(data, 10, fixed_points={0: (0, 0)})
        with self.assertRaises(ValueError):
            som.train(data, 10, fixed_points={0: (5, 0)})
        with self.assertRaises(ValueError):
            som.train(data, 10, fixed_points={2: (0, 0)})
        with self.assertRaises(ValueError):
            som.train(data, 10, fixed_points={0: (-1, 0)})
        with self.assertRaises(ValueError):
            som.train(data, 10, fixed_points={-1: (0, 0)})
        with self.assertRaises(TypeError):
            som.train(data, 10, fixed_points={'oops': (0, 0)})

    def test_use_epochs_variables(self):
        len_data = 100000
        num_epochs = 100
        random_gen = random.RandomState(1)
        iterations = _build_iteration_indexes(len_data, num_epochs,
                                              random_generator=random_gen,
                                              use_epochs=True)
        assert num_epochs*len_data == len(iterations)

        # checks whether all epochs share the same order of indexes
        first_epoch = iterations[0:len_data]
        for i in range(num_epochs):
            i_epoch = iterations[i*len_data:(i+1)*len_data]
            assert array_equal(first_epoch, i_epoch)

        # checks whether the decay_factor stays constant during one epoch
        # and that its values range from 0 to num_epochs-1
        decay_factors = []
        for t, iteration in enumerate(iterations):
            decay_factor = int(t / len_data)
            decay_factors.append(decay_factor)
        for i in range(num_epochs):
            decay_factors_i_epoch = decay_factors[i*len_data:(i+1)*len_data]
            assert decay_factors_i_epoch == [i]*len_data

    def test_random_weights_init(self):
        som = MiniSom(2, 2, 2, random_seed=1)
        som.random_weights_init(array([[1.0, .0]]))
        for w in som._weights:
            assert_array_equal(w[0], array([1.0, .0]))

    def test_pca_weights_init(self):
        som = MiniSom(2, 2, 2)
        som.pca_weights_init(array([[1.,  0.], [0., 1.], [1., 0.], [0., 1.]]))
        expected = array([[[1.91421356,  0.5],
                           [0.5,  -0.91421356]],
                          [[0.5, 1.91421356],
                           [-0.91421356,  0.5]]])
        assert_array_almost_equal(som._weights, expected)

    def test_pca_weights_init_requires_two_samples(self):
        som = MiniSom(2, 2, 2, random_seed=1)
        for data in (zeros((0, 2)), array([[1., 2.]])):
            with self.subTest(samples=len(data)):
                with self.assertRaisesRegex(ValueError, 'at least 2 samples'):
                    som.pca_weights_init(data)

    def test_distance_map(self):
        som = MiniSom(2, 2, 2, random_seed=1)
        som._weights = array([[[1.,  0.], [0., 1.]], [[1., 0.], [0., 1.]]])
        assert_array_equal(som.distance_map(), array([[1., 1.], [1., 1.]]))

        som = MiniSom(2, 2, 2, topology='hexagonal', random_seed=1)
        som._weights = array([[[1.,  0.], [0., 1.]], [[1., 0.], [0., 1.]]])
        assert_array_equal(som.distance_map(), array([[1., .5], [.5, 1.]]))

        # with weights equal to the euclidean coordinates of the neurons,
        # every neuron is at distance 1 from each of its hexagonal neighbors
        for x, y in [(4, 4), (5, 6), (5, 5)]:
            som = MiniSom(x, y, 2, topology='hexagonal')
            xx, yy = som.get_euclidean_coordinates()
            som._weights = einsum('kij->ijk', array([xx, yy]))
            assert_array_almost_equal(som.distance_map(scaling='mean'),
                                      ones((x, y)))

        som = MiniSom(3, 3, 1, random_seed=1)
        som._weights = array([[1, 0, 1], [0, 1, 0], [1, 0, 1]])
        dist = array([[2/3, 3/5, 2/3], [3/5, 4/8, 3/5], [2/3, 3/5, 2/3]])
        assert_array_equal(som.distance_map(scaling='mean'), dist/max(dist))

        with self.assertRaises(ValueError):
            som.distance_map(scaling='puppies')

    def test_distance_map_identical_weights(self):
        for topology in ['rectangular', 'hexagonal']:
            som = MiniSom(3, 2, 2, topology=topology, random_seed=1)
            som.random_weights_init(array([[2., 3.], [2., 3.]]))
            for scaling in ['sum', 'mean']:
                assert_array_equal(som.distance_map(scaling=scaling),
                                   zeros((3, 2)))

    def test_pickling(self):
        with open('som.p', 'wb') as outfile:
            pickle.dump(self.som, outfile)
        with open('som.p', 'rb') as infile:
            pickle.load(infile)
        os.remove('som.p')

    def test_callable_activation_distance(self):
        def euclidean(x, w):
            return linalg.norm(subtract(x, w), axis=-1)

        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        som1 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5,
                       activation_distance=euclidean, random_seed=1)
        som1.train_random(data, 10)
        som2 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som2.train_random(data, 10)
        # same state after training
        assert_array_almost_equal(som1._weights, som2._weights)

    def test_decay_function_value(self):
        with self.assertRaises(ValueError):
            MiniSom(5, 5, 2, decay_function='strawberry')
        MiniSom(5, 5, 2, decay_function='linear_decay_to_zero')
        som1 = MiniSom(5, 5, 2, decay_function=lambda x, y, z: 1)
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        som1.train(data, 10)

    def test_sigma_decay_function_value(self):
        with self.assertRaises(ValueError):
            MiniSom(5, 5, 2, sigma_decay_function='strawberry')
        som1 = MiniSom(5, 5, 2, sigma_decay_function='linear_decay_to_one')
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        som1.train(data, 10)

    def test_train_batch_offline(self):
        """Test that train_batch_offline reduces quantization error."""
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1]])
        q1 = som.quantization_error(data)
        som.train_batch_offline(data, 10)
        assert q1 > som.quantization_error(data)
        data = array([[1, 5], [6, 7]])
        q1 = som.quantization_error(data)
        som.train_batch_offline(data, 10, verbose=True)
        assert q1 > som.quantization_error(data)

    def test_train_batch_offline_random_seed(self):
        """Test that train_batch_offline produces
        consistent results with same seed."""
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        som1 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som1.train_batch_offline(data, 10)
        som2 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som2.train_batch_offline(data, 10)
        # same state after training
        assert_array_almost_equal(som1._weights, som2._weights)

    def test_train_batch_offline_convergence(self):
        """Test that train_batch_offline converges over iterations."""
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1], [2, 2], [3, 3]])
        # Train for a few iterations
        som.train_batch_offline(data, 5)
        q1 = som.quantization_error(data)
        # Train more
        som.train_batch_offline(data, 5)
        q2 = som.quantization_error(data)
        # Error should decrease or stay similar (converged)
        assert q2 <= q1 + 0.1  # Allow small tolerance for numerical variations

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast(self):
        """Test that train_batch_offline_fast reduces quantization error."""
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1]])
        q1 = som.quantization_error(data)
        som.train_batch_offline_fast(data, 10)
        assert q1 > som.quantization_error(data)
        data = array([[1, 5], [6, 7]])
        q1 = som.quantization_error(data)
        som.train_batch_offline_fast(data, 10, verbose=True)
        assert q1 > som.quantization_error(data)

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_random_seed(self):
        """Test that train_batch_offline_fast produces
        consistent results with same seed."""
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        som1 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som1.train_batch_offline_fast(data, 10)
        som2 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        som2.train_batch_offline_fast(data, 10)
        assert_array_almost_equal(som1._weights, som2._weights)

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_convergence(self):
        """Test that train_batch_offline_fast converges over iterations."""
        som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5, random_seed=1)
        data = array([[4, 2], [3, 1], [2, 2], [3, 3]])
        som.train_batch_offline_fast(data, 5)
        q1 = som.quantization_error(data)
        som.train_batch_offline_fast(data, 5)
        q2 = som.quantization_error(data)
        assert q2 <= q1 + 0.1

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_matches_non_numba(self):
        """Test that numba and non-numba versions produce similar results."""
        data = array([[0.1, 0.2, 0.3], [0.3, 0.8, 0.5], [0.9, 0.4, 0.2],
                      [0.5, 0.7, 0.9], [0.8, 0.1, 0.6], [0.2, 0.9, 0.4],
                      [0.6, 0.3, 0.8], [0.4, 0.5, 0.1], [0.7, 0.6, 0.7],
                      [0.1, 0.8, 0.9]])
        som1 = MiniSom(5, 5, 3, sigma=1.0, learning_rate=0.5, random_seed=1)
        som1.train_batch_offline(data, 10)
        som2 = MiniSom(5, 5, 3, sigma=1.0, learning_rate=0.5, random_seed=1)
        som2.train_batch_offline_fast(data, 10)
        assert_array_almost_equal(som1._weights, som2._weights, decimal=5)

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_all_neighborhoods(self):
        """Test numba training with all neighborhood functions."""
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        for neigh in ['gaussian', 'mexican_hat', 'bubble', 'triangle']:
            som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5,
                          neighborhood_function=neigh, random_seed=1)
            q1 = som.quantization_error(data)
            som.train_batch_offline_fast(data, 5)
            q2 = som.quantization_error(data)
            assert q2 <= q1, (
                f'Quantization error did not decrease for '
                f'neighborhood={neigh}')

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_all_distances(self):
        """Test numba training with all distance functions."""
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        for dist in ['euclidean', 'cosine', 'manhattan', 'chebyshev']:
            som = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5,
                          activation_distance=dist, random_seed=1)
            q1 = som.quantization_error(data)
            som.train_batch_offline_fast(data, 5)
            q2 = som.quantization_error(data)
            assert q2 <= q1, (
                f'Quantization error did not decrease for '
                f'distance={dist}')

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_all_combos_match(self):
        """Test numba matches non-numba for all neigh/dist combos."""
        data = array([[0.1, 0.2], [0.3, 0.8], [0.9, 0.4], [0.5, 0.7],
                      [0.8, 0.1], [0.2, 0.9], [0.6, 0.3], [0.4, 0.5],
                      [0.7, 0.6], [0.1, 0.8]])
        for neigh in ['gaussian', 'mexican_hat', 'bubble', 'triangle']:
            for dist in ['euclidean', 'cosine', 'manhattan', 'chebyshev']:
                som1 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5,
                               neighborhood_function=neigh,
                               activation_distance=dist, random_seed=42)
                som1.train_batch_offline(data, 3)
                som2 = MiniSom(5, 5, 2, sigma=1.0, learning_rate=0.5,
                               neighborhood_function=neigh,
                               activation_distance=dist, random_seed=42)
                som2.train_batch_offline_fast(data, 3)
                assert_array_almost_equal(
                    som1._weights, som2._weights, decimal=5,
                    err_msg=f'Mismatch for neigh={neigh}, dist={dist}')

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_unsupported_neighborhood(self):
        """Test that unsupported neighborhood raises ValueError."""
        som = MiniSom(5, 5, 2, sigma=1.0, random_seed=1)
        som.neighborhood = lambda *args: None
        som.neighborhood.__name__ = '_custom'
        data = array([[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            som.train_batch_offline_fast(data, 1)

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_train_batch_offline_fast_unsupported_distance(self):
        """Test that unsupported distance raises ValueError."""
        som = MiniSom(5, 5, 2, sigma=1.0, random_seed=1)
        som._activation_distance = lambda *args: None
        som._activation_distance.__name__ = '_custom'
        data = array([[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            som.train_batch_offline_fast(data, 1)

    @unittest.skipUnless(_NUMBA_AVAILABLE, 'numba not installed')
    def test_batch_offline_iteration_numba_direct(self):
        """Test _batch_offline_iteration_numba directly returns
        valid numerator/denominator arrays."""
        som = MiniSom(5, 5, 2, sigma=1.0, random_seed=1)
        data = array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        numerator, denominator = _batch_offline_iteration_numba(
            data, som._weights,
            som._xx, som._yy,
            som._neigx.astype(float64),
            som._neigy.astype(float64),
            1.0, 0, 0)
        assert numerator.shape == som._weights.shape
        assert denominator.shape == (5, 5)
        # All samples contribute, so denominator should be positive
        assert (denominator > 0).all()
        # Numerator should not be all zeros
        assert numerator.sum() > 0
