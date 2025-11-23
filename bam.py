import numpy as np

# --------- BAM Network Class (generic skeleton) ---------
class BAM:
    def __init__(self, X, Y):
        # X: patterns in first layer, Y: associated patterns in second layer
        self.X = np.array(X)
        self.Y = np.array(Y)

        # TODO: adjust learning rule if needed
        self.weights_XY = np.dot(self.X.T, self.Y)   # weights from X → Y
        self.weights_YX = np.dot(self.Y.T, self.X)   # weights from Y → X

    def activate_from_X(self, x_input):
        # TODO: change activation (e.g. threshold, bipolar) if required
        return np.sign(np.dot(x_input, self.weights_XY))

    def activate_from_Y(self, y_input):
        return np.sign(np.dot(y_input, self.weights_YX))

    def test_recall(self, x_input):
        """Recall pattern in Y given X."""
        return self.activate_from_X(x_input)

    def test_reverse_recall(self, y_input):
        """Recall pattern in X given Y."""
        return self.activate_from_Y(y_input)


# --------- Encoding helpers (adapt to your problem) ---------
def one_hot_encode(label, label_to_index):
    """Convert a label to one-hot vector."""
    vector = np.zeros(len(label_to_index))
    vector[label_to_index[label]] = 1
    return vector


# TODO: define your associated pairs (could be words, symbols, binary patterns, etc.)
pairs = [
    # Example: ("A", "1"), ("B", "2"), ...
    # ("dog", "bone"),
]

# Build label dictionaries
labels = list(set([p[0] for p in pairs] + [p[1] for p in pairs]))
label_to_index = {lab: i for i, lab in enumerate(labels)}
index_to_label = {i: lab for i, lab in enumerate(labels)}

# Build X and Y pattern sets
X = [one_hot_encode(p[0], label_to_index) for p in pairs]
Y = [one_hot_encode(p[1], label_to_index) for p in pairs]

# Initialize BAM network
bam_network = BAM(X, Y)

# --------- Test recall in both directions ---------
for a, b in pairs:
    # Recall from X → Y
    x_input = one_hot_encode(a, label_to_index)
    y_recalled = bam_network.test_recall(x_input)
    y_idx = np.argmax(y_recalled)  # TODO: adjust logic if using bipolar or other coding

    print(f"Input (X): {a} -> Recalled (Y): {index_to_label[y_idx]}")

    # Recall from Y → X
    y_input = one_hot_encode(b, label_to_index)
    x_recalled = bam_network.test_reverse_recall(y_input)
    x_idx = np.argmax(x_recalled)

    print(f"Input (Y): {b} -> Recalled (X): {index_to_label[x_idx]}")
