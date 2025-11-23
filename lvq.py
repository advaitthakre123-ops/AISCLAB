import numpy as np

class LVQ:
    def __init__(self, n_prototypes_per_class=1, learning_rate=0.1, n_epochs=20, random_state=None):
        """
        Simple LVQ skeleton.

        Parameters
        ----------
        n_prototypes_per_class : int
            Number of codebook (prototype) vectors per class.
        learning_rate : float
            Initial learning rate.
        n_epochs : int
            Number of epochs (full passes through the data).
        random_state : int or None
            For reproducibility.
        """
        self.n_prototypes_per_class = n_prototypes_per_class
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.random_state = random_state

        # will be set in fit()
        self.prototypes_ = None        # shape: (n_prototypes, n_features)
        self.prototype_labels_ = None  # shape: (n_prototypes,)

    def _init_prototypes(self, X, y):
        """
        Initialize prototypes.

        Basic idea (one simple option):
        - For each class, randomly pick `n_prototypes_per_class` samples
          from that class as initial prototypes.
        """
        rng = np.random.default_rng(self.random_state)
        classes = np.unique(y)
        prototypes = []
        prototype_labels = []

        for c in classes:
            X_c = X[y == c]
            # randomly choose some points as prototypes
            idx = rng.choice(len(X_c), size=self.n_prototypes_per_class, replace=False)
            prototypes.append(X_c[idx])
            prototype_labels.extend([c] * self.n_prototypes_per_class)

        self.prototypes_ = np.vstack(prototypes)
        self.prototype_labels_ = np.array(prototype_labels)

    def _find_winner(self, x):
        """
        Find index of the closest prototype to sample x.
        """
        # Euclidean distance
        distances = np.linalg.norm(self.prototypes_ - x, axis=1)
        winner_idx = np.argmin(distances)
        return winner_idx

    def fit(self, X, y):
        """
        Train LVQ model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self._init_prototypes(X, y)

        lr = self.learning_rate

        for epoch in range(self.n_epochs):
            # optionally shuffle (simple version)
            indices = np.arange(len(X))
            np.random.shuffle(indices)

            for i in indices:
                x_i = X[i]
                y_i = y[i]

                winner_idx = self._find_winner(x_i)
                w = self.prototypes_[winner_idx]
                w_label = self.prototype_labels_[winner_idx]

                # LVQ1 basic update rule:

                if w_label == y_i:
                    # move winner prototype closer
                    self.prototypes_[winner_idx] = w + lr * (x_i - w)
                else:
                    # move winner prototype away
                    self.prototypes_[winner_idx] = w - lr * (x_i - w)

            # OPTIONAL: decay learning rate, e.g.:
            # lr = self.learning_rate * (1.0 - (epoch + 1) / self.n_epochs)

        return self

    def predict(self, X):
        """
        Predict class labels for samples in X.
        """
        X = np.asarray(X, dtype=float)
        y_pred = []

        for x in X:
            winner_idx = self._find_winner(x)
            y_pred.append(self.prototype_labels_[winner_idx])

        return np.array(y_pred)

    def predict_proba(self, X):
        """
        OPTIONAL: You could implement a soft voting scheme here.
        Skeleton just returns one-hot based on nearest prototype.
        """
        X = np.asarray(X, dtype=float)
        classes = np.unique(self.prototype_labels_)
        class_to_idx = {c: i for i, c in enumerate(classes)}

        probs = np.zeros((len(X), len(classes)))

        for i, x in enumerate(X):
            winner_idx = self._find_winner(x)
            c = self.prototype_labels_[winner_idx]
            probs[i, class_to_idx[c]] = 1.0

        return probs, classes


# Example usage (toy):
if __name__ == "__main__":
    # toy data
    X = np.array([[0.0, 0.0],
                  [0.1, -0.1],
                  [1.0, 1.0],
                  [0.9, 1.1]])
    y = np.array([0, 0, 1, 1])

    model = LVQ(n_prototypes_per_class=1, learning_rate=0.2, n_epochs=10, random_state=42)
    model.fit(X, y)

    print("Prototypes:\n", model.prototypes_)
    print("Prototype labels:", model.prototype_labels_)

    preds = model.predict(X)
    print("Predictions:", preds)
