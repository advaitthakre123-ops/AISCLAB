import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

# --- Activation Functions (Edit as needed) ---
def sym_hard_limit(values):
    return np.where(values >= 0, 1, -1)  # TODO: adjust output if required

def binary_threshold(values):
    return np.where(values >= 0, 1, 0)  # TODO: modify threshold rule if needed

def bipolar_threshold(values):
    return np.where(values >= 0, 1, -1)

def saturating_linear_fn(values):
    # TODO: modify lower/upper saturation limits if needed
    return np.where(values < 0, 0, np.where(values > 1, 1, values))

def tan_sigmoid(values):
    return np.tanh(values)

def log_sigmoid(values):
    return 1 / (1 + np.exp(-values))

# --- Input Range for Plotting ---
input_range = np.linspace(-5, 5, 100)  # TODO: adjust range if required

# --- List of Activation Functions to Plot ---
activation_funcs = {
    "Symmetric Hard Limit": sym_hard_limit,
    "Binary Threshold": binary_threshold,
    "Bipolar Threshold": bipolar_threshold,
    "Saturating Linear": saturating_linear_fn,
    "Tanh Sigmoid": tan_sigmoid,
    "Logistic Sigmoid": log_sigmoid
}

# --- Plot Skeleton ---
plt.figure(figsize=(12, 10))
for idx, (func_name, func) in enumerate(activation_funcs.items(), 1):
    plt.subplot(3, 2, idx)
    plt.plot(input_range, func(input_range))  # TODO: change plotting variable if needed
    plt.title(func_name)
    plt.grid(True)

plt.tight_layout()
plt.show()

# --- Input / Output Data (Replace with your practical dataset) ---
inputs = np.array([
    # TODO: replace rows with required input patterns
])

outputs = np.array([
    # TODO: replace with target outputs
])

# --- Neural Network Model Skeleton ---
nn_model = MLPClassifier(
    hidden_layer_sizes=(8,),     # TODO: adjust hidden layer structure
    activation='tanh',           # TODO: choose activation ('relu', 'logistic', 'tanh', etc.)
    solver='adam',               # TODO: change solver if required
    alpha=0.0,                   # regularization (edit if needed)
    learning_rate_init=0.01,     # TODO: adjust LR
    max_iter=5000,               # training iterations
    tol=1e-8,                    # stopping tolerance
    n_iter_no_change=200,        # early stopping patience
    random_state=42              # TODO: remove/modify for randomness
)

# --- Training ---
# TODO: ensure inputs and outputs match question requirements
nn_model.fit(inputs, outputs)

# --- Prediction ---
predictions = nn_model.predict(inputs)

# --- Output Results (Format as required in exam) ---
print("\n--- Neural Network Results ---")
for idx, (inp_vec, pred) in enumerate(zip(inputs, predictions)):
    print(f"Input: {inp_vec} -> Predicted: {pred} (Target: {outputs[idx]})")

print("\nTraining Accuracy:", nn_model.score(inputs, outputs) * 100, "%")
