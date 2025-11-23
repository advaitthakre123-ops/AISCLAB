import numpy as np

class KSOFM:
    def __init__(self, input_dim, grid_rows, grid_cols,
                 learning_rate=0.1, radius=None, n_epochs=100):
        """
        Kohonen Self-Organizing Feature Map (KSOFM) skeleton.
        TODO: adjust hyperparameters as per question.
        """
        self.input_dim = input_dim
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs

        # neighborhood radius
        self.radius_initial = radius if radius is not None else max(grid_rows, grid_cols) / 2

        # weight matrix: (rows * cols, input_dim)
        self.weights = np.random.rand(grid_rows * grid_cols, input_dim)

        # Precompute neuron positions in grid
        self._neuron_positions = self._create_grid_positions()

    def _create_grid_positions(self):
        """Create (row, col) positions for each neuron in grid."""
        positions = []
        for i in range(self.grid_rows):
            for j in range(self.grid_cols):
                positions.append(np.array([i, j]))
        return np.array(positions)  # shape: (num_neurons, 2)

    def _find_bmu(self, x):
        """
        Find Best Matching Unit (BMU) for input x.
        x: shape (input_dim,)
        """
        # Euclidean distance to all weight vectors
        diffs = self.weights - x
        dists = np.linalg.norm(diffs, axis=1)
        bmu_index = np.argmin(dists)
        return bmu_index

    def _decay_learning_rate(self, epoch):
        """Optional: simple exponential decay of learning rate."""
        # TODO: change decay formula as required
        return self.learning_rate * np.exp(-epoch / self.n_epochs)

    def _decay_radius(self, epoch):
        """Optional: simple exponential decay of neighborhood radius."""
        # TODO: change decay formula as required
        return self.radius_initial * np.exp(-epoch / self.n_epochs)

    def _neighborhood_function(self, bmu_index, radius):
        """
        Compute neighborhood function values for all neurons.
        Returns array of shape (num_neurons,)
        """
        # BMU position
        bmu_pos = self._neuron_positions[bmu_index]

        # squared distances in grid space
        sq_dists = np.sum((self._neuron_positions - bmu_pos) ** 2, axis=1)

        # Gaussian neighborhood
        if radius <= 0:
            return np.zeros_like(sq_dists)

        return np.exp(-sq_dists / (2 * (radius ** 2)))

    def train(self, X):
        """
        Train SOM with input data X.
        X: array of shape (n_samples, input_dim)
        """
        for epoch in range(self.n_epochs):
            # optional: shuffle data each epoch
            np.random.shuffle(X)

            # decay parameters
            lr_t = self._decay_learning_rate(epoch)
            r_t = self._decay_radius(epoch)

            for x in X:
                # find BMU
                bmu_index = self._find_bmu(x)

                # neighborhood influence for each neuron
                h = self._neighborhood_function(bmu_index, r_t)  # shape: (num_neurons,)

                # update rule: w_i(t+1) = w_i(t) + lr * h_i * (x - w_i)
                # expand h to (num_neurons, 1) to broadcast over input_dim
                h_expanded = h[:, np.newaxis]
                self.weights += lr_t * h_expanded * (x - self.weights)

            # TODO: print or log intermediate status if needed
            # print(f"Epoch {epoch+1}/{self.n_epochs}, lr={lr_t:.4f}, radius={r_t:.4f}")

    def map_sample(self, x):
        """
        Map a single input x to BMU grid coordinates.
        Returns (row, col).
        """
        bmu_index = self._find_bmu(x)
        row = bmu_index // self.grid_cols
        col = bmu_index % self.grid_cols
        return row, col

    def get_weight_grid(self):
        """
        Reshape weights back to (rows, cols, input_dim) for visualization.
        """
        return self.weights.reshape(self.grid_rows, self.grid_cols, self.input_dim)


# --------------- Example usage (skeleton) ---------------
if __name__ == "__main__":
    # TODO: replace with actual data (e.g. normalized input vectors)
    # X should be of shape (n_samples, input_dim)
    input_dim = 3          # e.g. 3D input
    n_samples = 100
    X = np.random.rand(n_samples, input_dim)  # dummy data

    # TODO: set grid size & training params as per question
    som = KSOFM(
        input_dim=input_dim,
        grid_rows=5,
        grid_cols=5,
        learning_rate=0.1,
        n_epochs=100
    )

    som.train(X)

    # Example: map a test sample
    test_sample = np.array([0.2, 0.8, 0.5])   # TODO: replace with real sample
    r, c = som.map_sample(test_sample)
    print(f"Test sample mapped to neuron at position: ({r}, {c})")
