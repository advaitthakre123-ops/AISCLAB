import numpy as np
import matplotlib.pyplot as plt

# --------- Membership & Fuzzy Logic Functions (generic) ---------
def triangular_membership(x, a, b, c):
    # TODO: adjust membership shape if required
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a)
    elif b < x < c:
        return (c - x) / (c - b)
    return 0.0


def fuzzify_inputs(inputs, mf_params):
    """Compute membership values for all variables/membership functions."""
    fv = {}
    for var_name, x in inputs.items():
        fv[var_name] = {}
        for mf_name, params in mf_params[var_name].items():
            fv[var_name][mf_name] = triangular_membership(x, *params)
    return fv


def compute_rule_strengths(fv, rules):
    """Compute firing strength of each rule."""
    s = []
    for rule in rules:
        strength = 1.0
        for var_name, mf_name in rule.items():
            strength *= fv[var_name][mf_name]  # AND = product
        s.append(strength)
    return np.array(s)


def normalize_rule_strengths(strengths):
    """Normalize firing strengths."""
    total = np.sum(strengths)
    if total == 0:
        return np.zeros_like(strengths)
    return strengths / total


def compute_consequent_outputs(inputs, params):
    """Compute linear consequent outputs for each rule."""
    out = []
    # TODO: rename / change input variables as per problem
    x1 = inputs['Distance']
    x2 = inputs['Slope']
    x3 = inputs['Speed']
    for p, q, r, s in params:
        out.append(p * x1 + q * x2 + r * x3 + s)
    return np.array(out)


def compute_anfis_output(ws, cons_out):
    """Weighted sum of rule outputs."""
    return np.sum(ws * cons_out)


def anfis_controller(inputs, mf_params, rules, conseq):
    """Single forward pass through ANFIS."""
    l1 = fuzzify_inputs(inputs, mf_params)
    l2 = compute_rule_strengths(l1, rules)
    l3 = normalize_rule_strengths(l2)
    l4 = compute_consequent_outputs(inputs, conseq)
    return compute_anfis_output(l3, l4)


# --------- Define Membership Functions (edit for your variables) ---------
membership_params = {
    'Distance': {
        # TODO: adjust/rename membership functions & parameters
        'Near': (0, 0, 60),
        'Far': (40, 100, 100)
    },
    'Slope': {
        'Downhill': (-5, -2, 1),
        'Uphill': (0, 3, 5)
    },
    'Speed': {
        'Slow': (0, 25, 50),
        'Fast': (30, 70, 100)
    }
}

# --------- Rule Base (one dict per rule) ---------
rules = [
    # TODO: edit rule combinations as per question
    {'Distance': 'Near', 'Slope': 'Downhill', 'Speed': 'Slow'},
    {'Distance': 'Near', 'Slope': 'Downhill', 'Speed': 'Fast'},
    {'Distance': 'Near', 'Slope': 'Uphill', 'Speed': 'Slow'},
    {'Distance': 'Near', 'Slope': 'Uphill', 'Speed': 'Fast'},
    {'Distance': 'Far', 'Slope': 'Downhill', 'Speed': 'Slow'},
    {'Distance': 'Far', 'Slope': 'Downhill', 'Speed': 'Fast'},
    {'Distance': 'Far', 'Slope': 'Uphill', 'Speed': 'Slow'},
    {'Distance': 'Far', 'Slope': 'Uphill', 'Speed': 'Fast'}
]

# --------- Dataset (input-output samples) ---------
dataset = [
    # TODO: replace with problem-specific data samples
    # {'Distance': d_val, 'Slope': s_val, 'Speed': v_val, 'Output': y_val},
]


# --------- Build Linear System for Consequent Parameters ---------
W = []  # design matrix
Y = []  # target vector

for data in dataset:
    inp = {
        'Distance': data['Distance'],
        'Slope': data['Slope'],
        'Speed': data['Speed']
    }

    fv = fuzzify_inputs(inp, membership_params)
    s = compute_rule_strengths(fv, rules)
    n = normalize_rule_strengths(s)

    row = []
    # For each rule, add [w*x1, w*x2, w*x3, w]
    for w in n:
        row.extend([
            w * inp['Distance'],
            w * inp['Slope'],
            w * inp['Speed'],
            w
        ])

    W.append(row)
    Y.append(data['Output'])

W = np.array(W)
Y = np.array(Y)

# --------- Solve for Consequent Parameters (Least Squares) ---------
# TODO: ensure number of rules and variables match above
if len(W) > 0:
    coeffs, _, _, _ = np.linalg.lstsq(W, Y, rcond=None)
    consequents = coeffs.reshape((len(rules), 4))  # (p, q, r, s per rule)
else:
    consequents = np.zeros((len(rules), 4))  # placeholder if dataset empty

# --------- Evaluate Model on Dataset ---------
predictions = []
for data in dataset:
    inp = {
        'Distance': data['Distance'],
        'Slope': data['Slope'],
        'Speed': data['Speed']
    }
    predictions.append(anfis_controller(inp, membership_params, rules, consequents))

actual = np.array([d['Output'] for d in dataset]) if dataset else np.array([])
predicted = np.array(predictions) if predictions else np.array([])

# --------- Performance Metrics (optional) ---------
if len(actual) > 0:
    rmse = np.sqrt(np.mean((predicted - actual) ** 2))
    mae = np.mean(np.abs(predicted - actual))
    r2 = 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - np.mean(actual)) ** 2)

    print("Model Predictions →", list(predicted))
    print("\nPerformance Metrics")
    print("  - RMSE:", f"{rmse:.3f}")
    print("  - MAE :", f"{mae:.3f}")
    print("  - R²  :", f"{r2:.3f}")
else:
    print("No data in dataset. Please fill 'dataset' with samples.")

# --------- Plotting (edit/remove as per question) ---------
if len(actual) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Actual vs Predicted
    axes[0].plot(actual, label='Actual', marker='o')
    axes[0].plot(predicted, label='Predicted', marker='x')
    axes[0].set_title('ANFIS Predicted vs Actual')
    axes[0].set_xlabel('Sample')
    axes[0].set_ylabel('Output')
    axes[0].grid(True)
    axes[0].legend()

    # Error plot
    errors = predicted - actual
    axes[1].bar(range(len(errors)), errors)
    axes[1].axhline(0, linestyle='--')
    axes[1].set_title('Prediction Errors')
    axes[1].set_xlabel('Sample')
    axes[1].set_ylabel('Error')
    axes[1].grid(True)

    plt.tight_layout()
    # TODO: change filename or remove save if not needed
    plt.savefig("anfis_results.png", dpi=300)
    plt.show()
