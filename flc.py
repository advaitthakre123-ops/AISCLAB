import math
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

# ---------- Basic membership functions (reuse for any fuzzy system) ----------
def _trimf(x, params):
    """Triangular membership function."""
    a, b, c = params
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a)
    elif b < x < c:
        return (c - x) / (c - b)
    return 0.0


def _trapmf(x, params):
    """Trapezoidal membership function."""
    a, b, c, d = params
    if x <= a or x >= d:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a)
    elif b < x <= c:
        return 1.0
    elif c < x < d:
        return (d - x) / (d - c)
    return 0.0


# ---------- Generic fuzzy inference system class (edit for your problem) ----------
class GearFaultSystem:
    def __init__(self):
        # Universe of discourse for output (e.g., 0–100 scale)
        self.output_universe = list(range(101))  # TODO: change range if needed

        # TODO: rename variables and tune membership parameters as per your system
        self.input_mfs = {
            'rms': {
                'Low':        (lambda x: _trapmf(x, [0, 0, 1, 2.5])),
                'Medium':     (lambda x: _trimf(x, [1.5, 3, 4.5])),
                'High':       (lambda x: _trimf(x, [3.5, 5, 6.5])),
                'Very_High':  (lambda x: _trapmf(x, [5.5, 7, 10, 10]))
            },
            'kurtosis': {
                'Low':        (lambda x: _trapmf(x, [2, 2, 3, 4])),
                'Medium':     (lambda x: _trimf(x, [3, 4.5, 6])),
                'High':       (lambda x: _trimf(x, [5, 7, 9])),
                'Very_High':  (lambda x: _trapmf(x, [8, 9.5, 11, 11]))
            },
            'crest_factor': {
                'Low':        (lambda x: _trapmf(x, [1, 1, 2.5, 4.5])),
                'Medium':     (lambda x: _trimf(x, [3.5, 6, 8.5])),
                'High':       (lambda x: _trimf(x, [7, 10, 13])),
                'Very_High':  (lambda x: _trapmf(x, [11, 14, 16, 16]))
            },
            'freq_energy': {
                'Low':        (lambda x: _trapmf(x, [0, 0, 0.1, 0.3])),
                'Medium':     (lambda x: _trimf(x, [0.2, 0.4, 0.6])),
                'High':       (lambda x: _trimf(x, [0.5, 0.7, 0.9])),
                'Very_High':  (lambda x: _trapmf(x, [0.8, 0.95, 1, 1]))
            }
        }

        # Output linguistic terms and membership functions
        self.output_mfs = {
            'Healthy':        (lambda x: _trapmf(x, [0, 0, 10, 25])),
            'Minor_Wear':     (lambda x: _trimf(x, [15, 35, 55])),
            'Broken_Tooth':   (lambda x: _trimf(x, [45, 65, 85])),
            'Severe_Damage':  (lambda x: _trapmf(x, [75, 90, 100, 100]))
        }

    # ---------- Fuzzification ----------
    def _fuzzify(self, inputs):
        """
        inputs: dict like {'rms': value, 'kurtosis': value, ...}
        returns: nested dict variable -> term -> membership degree
        """
        return {
            var: {term: mf(inputs[var]) for term, mf in self.input_mfs[var].items()}
            for var in inputs
        }

    # ---------- Rule base (EDIT rule logic as per your question) ----------
    def _apply_rules(self, f):
        # Example rule structure using min/max composition (Mamdani type)
        r1 = min(f['rms']['Low'], f['kurtosis']['Low'], f['crest_factor']['Low'])
        r2 = max(f['rms']['Medium'], f['freq_energy']['Medium'])
        r3 = max(f['rms']['High'], f['kurtosis']['High'], f['crest_factor']['High'])
        r4 = max(f['rms']['Very_High'], f['kurtosis']['Very_High'], f['crest_factor']['Very_High'])
        r5 = max(f['freq_energy']['High'], f['freq_energy']['Very_High'])
        r6 = min(f['kurtosis']['Very_High'], f['crest_factor']['Very_High'])

        # Map rule strengths to output terms
        return {
            'Healthy':        r1,
            'Minor_Wear':     r2,
            'Broken_Tooth':   max(r3, r5),
            'Severe_Damage':  max(r4, r6)
        }

    # ---------- Aggregation and implication ----------
    def _aggregate_and_imply(self, strengths):
        """
        strengths: dict term -> firing strength
        returns: aggregated membership values over output_universe
        """
        out = [0.0] * len(self.output_universe)
        for i, x in enumerate(self.output_universe):
            a = min(strengths['Healthy'],       self.output_mfs['Healthy'](x))
            b = min(strengths['Minor_Wear'],    self.output_mfs['Minor_Wear'](x))
            c = min(strengths['Broken_Tooth'],  self.output_mfs['Broken_Tooth'](x))
            d = min(strengths['Severe_Damage'], self.output_mfs['Severe_Damage'](x))
            out[i] = max(a, b, c, d)
        return out

    # ---------- Defuzzification (centroid) ----------
    def _defuzzify_centroid(self, agg):
        num = sum(mu * x for mu, x in zip(agg, self.output_universe))
        den = sum(agg)
        return num / den if den else 0.0

    # ---------- Full pipeline for one crisp input sample ----------
    def compute(self, crisp_inputs):
        """
        crisp_inputs: dict of crisp values for each input variable.
        returns: defuzzified scalar value, aggregated membership list.
        """
        f = self._fuzzify(crisp_inputs)
        strengths = self._apply_rules(f)
        agg = self._aggregate_and_imply(strengths)
        value = self._defuzzify_centroid(agg)

        # TODO: keep/modify prints based on exam requirement
        print("\n[ Inputs ]", crisp_inputs)
        print(f"[ Rule Strengths ] Healthy:{strengths['Healthy']:.2f} | "
              f"Broken_Tooth:{strengths['Broken_Tooth']:.2f}")
        print(f"[ Health Index ] {value:.2f}")

        return value, agg


# ---------- Simple RMSE helper ----------
def calculate_rmse(pred, actual):
    mse = sum((p - a) ** 2 for p, a in zip(pred, actual)) / len(pred)
    return math.sqrt(mse)


# ---------- Plotting helper (can be simplified or split if needed) ----------
def plot_all_graphs(system, aggregated_sets, predicted, actual):
    fig = plt.figure(figsize=(18, 18))
    fig.suptitle("Combined Fuzzy System Visualizations", fontsize=18)

    # Aggregated fuzzy outputs for all test cases
    ax1 = fig.add_subplot(3, 2, 1)
    for agg in aggregated_sets:
        ax1.plot(system.output_universe, agg, linewidth=2)
    ax1.set_title("Aggregated Fuzzy Outputs")
    ax1.set_xlabel("Output Variable")
    ax1.set_ylabel("Membership")
    ax1.grid(True)

    # Example: membership functions for one input variable (rms)
    xs = [i * 0.1 for i in range(101)]
    ax2 = fig.add_subplot(3, 2, 2)
    for term, mf in system.input_mfs['rms'].items():  # TODO: change key for other inputs
        ax2.plot(xs, [mf(x) for x in xs], label=term)
    ax2.set_title("RMS Membership Functions")
    ax2.legend()
    ax2.grid(True)

    # Predicted vs actual scatter
    ax3 = fig.add_subplot(3, 2, 3)
    ax3.scatter(actual, predicted, s=80)
    ax3.plot([0, 100], [0, 100], 'r--')  # reference line (edit range if needed)
    ax3.set_title("Predicted vs Actual")
    ax3.set_xlabel("Actual")
    ax3.set_ylabel("Predicted")
    ax3.grid(True)

    # Prediction trend over test cases
    ax4 = fig.add_subplot(3, 2, 4)
    ax4.plot(actual, 'g-o', label='Actual')
    ax4.plot(predicted, 'b-s', label='Predicted')
    ax4.set_title("Prediction Across Test Cases")
    ax4.set_xlabel("Test Case")
    ax4.set_ylabel("Output Value")
    ax4.legend()
    ax4.grid(True)

    # Residuals
    ax5 = fig.add_subplot(3, 2, 5)
    res = [p - a for p, a in zip(predicted, actual)]
    ax5.bar(range(1, len(res) + 1), res, color='orange')
    ax5.set_title("Prediction Residuals")
    ax5.set_xlabel("Test Case")
    ax5.set_ylabel("Residual")
    ax5.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    # TODO: change filename or remove saving if not required
    plt.savefig("all_plots.png", dpi=300)
    print("\n[ Saved ] all_plots.png\n")


# ---------- Example usage / test harness (edit test cases as per question) ----------
if __name__ == '__main__':
    system = GearFaultSystem()

    # TODO: replace with question-specific test cases and target outputs
    test_cases = [
        ({'rms': 1.2, 'kurtosis': 3.1, 'crest_factor': 2.5, 'freq_energy': 0.1}, 20),
        ({'rms': 2.8, 'kurtosis': 5.0, 'crest_factor': 5.5, 'freq_energy': 0.3}, 40),
        ({'rms': 4.5, 'kurtosis': 8.0, 'crest_factor': 9.0, 'freq_energy': 0.7}, 70),
        ({'rms': 6.0, 'kurtosis': 10.0, 'crest_factor': 13.0, 'freq_energy': 0.9}, 90)
    ]

    predicted, actual, aggregated_sets = [], [], []

    for inp, true_val in test_cases:
        val, agg = system.compute(inp)
        predicted.append(val)
        actual.append(true_val)
        aggregated_sets.append(agg)

    # Metrics (keep/remove based on requirement)
    rmse = calculate_rmse(predicted, actual)
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    print("\n[ Metrics ]")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE: {mae:.3f}")
    print(f"R²: {r2:.3f}")

    # Plot all graphs
    plot_all_graphs(system, aggregated_sets, predicted, actual)
