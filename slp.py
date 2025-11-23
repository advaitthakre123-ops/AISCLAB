import numpy as np

# --- Activation function (edit if needed) ---
def sigmoid(x):
    return 1 / (1 + np.exp(-x))  # TODO: change activation if required

def sigmoid_output(x):
    # TODO: adjust decision threshold if needed
    return np.where(sigmoid(x) >= 0.5, 1, 0)


# --- Training data (replace with question-specific data) ---
X = np.array([
    # TODO: fill input patterns, e.g. [x1, x2, x3]
    # [0, 0, 0],
])
y = np.array([
    # TODO: fill corresponding target outputs, shape (n_samples, 1)
    # [0],
])


# Globals for weights and bias (single-layer perceptron)
weights = None
bias = None


def train(learning_rate, epochs):
    """Train perceptron using custom update rule."""
    global weights, bias

    # TODO: set correct input dimension here
    input_dim = X.shape[1]

    # initialize weights and bias
    weights = np.random.rand(input_dim, 1)
    bias = np.random.rand(1)

    for epoch in range(epochs):
        total_error = 0

        for i in range(len(X)):
            net_input = np.dot(X[i], weights) + bias
            output = sigmoid_output(net_input)  # TODO: use raw sigmoid if needed

            error = y[i] - output
            total_error += abs(error[0])

            # Perceptron weight update (edit rule if required)
            weights += learning_rate * error * X[i].reshape(input_dim, 1)
            bias += learning_rate * error

        # TODO: comment out in exam if no need to show training progress
        print(f"Epoch {epoch + 1} - Total Error: {total_error}")

    print("\nTraining complete.")
    print("Final Weights:", weights.ravel())
    print("Final Bias:", bias)


def test():
    """Test perceptron on all training samples (or custom samples)."""
    global weights, bias

    if weights is None or bias is None:
        print("Model not trained yet! Please train first.")
        return

    print("\nTesting the Perceptron:")
    for i in range(len(X)):
        net_input = np.dot(X[i], weights) + bias
        output = sigmoid_output(net_input)  # TODO: match with train() activation
        print(f"Input: {X[i]}  Expected: {y[i][0]}  Predicted: {output[0]}")


# --- Simple menu loop (optional, adapt text as per question) ---
while True:
    print("\n--- Perceptron Menu ---")  # TODO: rename as per problem statement
    print("1. Train")
    print("2. Test")
    print("3. Exit")

    choice = input("Enter your choice: ")

    if choice == '1':
        lr = float(input("Enter learning rate (e.g. 0.1): "))  # TODO: fix LR if required
        ep = int(input("Enter number of epochs: "))
        train(lr, ep)
    elif choice == '2':
        test()
    elif choice == '3':
        print("Exiting program.")
        break
    else:
        print("Invalid choice! Try again.")
