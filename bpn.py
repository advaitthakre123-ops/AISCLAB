import tkinter as tk
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Basic activation (change if required) ---
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --- Forward / Backward pass for 1-hidden-layer NN ---
def forward_pass(X, w1, b1, w2, b2):
    h_in = np.dot(X, w1) + b1
    h_out = sigmoid(h_in)          # hidden layer output

    o_in = np.dot(h_out, w2) + b2
    out = sigmoid(o_in)            # final output (for binary classification)

    return h_in, h_out, o_in, out


def backward_pass(X, y, h_out, out, w2, lr):
    # error at output
    err = y - out
    d_out = err * out * (1 - out)  # derivative of sigmoid

    # gradients for output layer
    dw2 = lr * np.dot(h_out.T, d_out)
    db2 = lr * np.sum(d_out, axis=0, keepdims=True)

    # backprop to hidden layer
    h_err = np.dot(d_out, w2.T)
    d_h = h_err * h_out * (1 - h_out)

    # gradients for input → hidden
    dw1 = lr * np.dot(X.T, d_h)
    db1 = lr * np.sum(d_h, axis=0, keepdims=True) * lr  # TODO: remove extra lr if not needed

    return dw1, db1, dw2, db2


# --- Data loading / preprocessing (EDIT as per question) ---
# TODO: replace "data.csv" with given file name or dataset path
df = pd.read_csv("data.csv")

# TODO: adjust target encoding and feature selection
df["diagnosis_encoded"] = df["diagnosis"].map({"M": 1, "B": 0})

cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
# TODO: drop unwanted columns
cols.remove("id")
cols.remove("Unnamed: 32")

data = df[cols]

# TODO: adjust train / test split indices or use sklearn split
train_idx = list(range(1, 41))
test_idx = list(range(41, 61))

y_train = data.loc[train_idx, "diagnosis_encoded"]
y_test = data.loc[test_idx, "diagnosis_encoded"]

X_train_raw = data.loc[train_idx].drop("diagnosis_encoded", axis=1)
X_test_raw = data.loc[test_idx].drop("diagnosis_encoded", axis=1)

# Min-max normalization (keep or change)
minv, maxv = X_train_raw.min(), X_train_raw.max()
X_train = (X_train_raw - minv) / (maxv - minv + 1e-8)
X_test = (X_test_raw - minv) / (maxv - minv + 1e-8)

# --- Network initialization (change sizes if needed) ---
n_in = X_train.shape[1]   # input features
n_h = 10                  # TODO: change hidden neurons
n_out = 1                 # binary output

w1 = np.random.randn(n_in, n_h) * np.sqrt(2 / n_in)
b1 = np.random.randn(1, n_h)
w2 = np.random.randn(n_h, n_out) * np.sqrt(2 / n_h)
b2 = np.random.randn(1, n_out)

# --- Training loop ---
lr = float(input("Enter Learning Rate: "))  # TODO: fix learning rate instead of input if required
epochs = int(input("Enter epochs: "))

for e in range(epochs):
    h_in, h_out, o_in, o = forward_pass(X_train.values, w1, b1, w2, b2)

    dw1, db1, dw2, db2 = backward_pass(
        X_train.values,
        y_train.values.reshape(-1, 1),
        h_out,
        o,
        w2,
        lr
    )

    # weight update
    w1 += dw1
    b1 += db1
    w2 += dw2
    b2 += db2

    # TODO: comment these prints if not needed in exam
    print(f"\nEpoch {e + 1}")
    print("W1:\n", w1)
    print("B1:\n", b1)
    print("W2:\n", w2)
    print("B2:\n", b2)

# --- Testing ---
print("\nTesting...")
_, _, _, o_t = forward_pass(X_test.values, w1, b1, w2, b2)
pred = (o_t > 0.5).astype(int)  # TODO: adjust threshold if needed

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))


# --- Tkinter visualizer (optional, keep/remove based on question) ---
class NNViewer:
    def __init__(self, master, w1, b1, w2, b2, xrow, ytrue):
        self.master = master
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
        self.xrow = xrow
        self.ytrue = ytrue

        # drawing parameters
        self.r = 25
        self.x_gap = 500
        self.y_gap = 80

        # scrollable canvas
        self.canvas = tk.Canvas(
            master,
            width=1500,
            height=800,
            bg="white",
            scrollregion=(0, 0, 3500, 2500)
        )
        self.hbar = tk.Scrollbar(master, orient="horizontal", command=self.canvas.xview)
        self.vbar = tk.Scrollbar(master, orient="vertical", command=self.canvas.yview)

        self.canvas.config(xscrollcommand=self.hbar.set, yscrollcommand=self.vbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.hbar.grid(row=1, column=0, sticky="we")
        self.vbar.grid(row=0, column=1, sticky="ns")

        self.btn = tk.Button(master, text="Forward Pass", command=self.forward_and_update)
        self.btn.grid(row=2, column=0, pady=5)

        self.info = tk.Label(master, text="", font=("Arial", 12))
        self.info.grid(row=3, column=0, pady=5)

        self.master.grid_rowconfigure(0, weight=1)
        self.master.grid_columnconfigure(0, weight=1)

        self.node_text = {}
        self.draw_network()

    def draw_network(self, activ=None):
        self.canvas.delete("all")
        self.node_text = {}
        self.pos = {}

        layers = [
            ("input", self.w1.shape[0]),
            ("hidden", self.w1.shape[1]),
            ("output", self.w2.shape[1])
        ]

        # draw nodes
        for li, (nm, nodes) in enumerate(layers):
            x = 200 + li * self.x_gap
            y0 = 100
            for j in range(nodes):
                y = y0 + j * self.y_gap
                nid = f"{nm}_{j}"
                self.pos[nid] = (x, y)
                val = ""

                if activ and nm in activ:
                    val = f"{activ[nm][j]:.3f}"

                self.canvas.create_oval(
                    x - self.r, y - self.r,
                    x + self.r, y + self.r,
                    fill="#fafafa",
                    outline="black"
                )
                self.canvas.create_text(x, y, text=str(j))

                if val:
                    self.node_text[nid] = self.canvas.create_text(
                        x,
                        y + self.r + 12,
                        text=val,
                        font=("Arial", 9)
                    )

                if nm == "hidden":
                    self.canvas.create_text(
                        x,
                        y - self.r - 12,
                        text=f"b={self.b1[0, j]:.2f}",
                        font=("Arial", 8)
                    )
                if nm == "output":
                    self.canvas.create_text(
                        x,
                        y - self.r - 12,
                        text=f"b={self.b2[0, 0]:.2f}",
                        font=("Arial", 8)
                    )

        # draw input → hidden connections
        for i in range(self.w1.shape[0]):
            for j in range(self.w1.shape[1]):
                x1, y1 = self.pos[f"input_{i}"]
                x2, y2 = self.pos[f"hidden_{j}"]
                self.canvas.create_line(x1 + self.r, y1, x2 - self.r, y2, fill="gray")
                off = ((j % 4) - 1.5) * 18
                self.canvas.create_text(
                    (x1 + x2) / 2 + off,
                    (y1 + y2) / 2 - 8,
                    text=f"{self.w1[i, j]:.2f}",
                    font=("Arial", 7),
                    fill="blue"
                )

        # draw hidden → output connections
        for j in range(self.w1.shape[1]):
            for k in range(self.w2.shape[1]):
                x1, y1 = self.pos[f"hidden_{j}"]
                x2, y2 = self.pos[f"output_{k}"]
                self.canvas.create_line(x1 + self.r, y1, x2 - self.r, y2, fill="gray")
                self.canvas.create_text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    text=f"{self.w2[j, k]:.2f}",
                    font=("Arial", 7),
                    fill="blue"
                )

    def forward_and_update(self):
        xin = self.xrow.reshape(1, -1)
        h_in, h_out, o_in, o = forward_pass(xin, self.w1, self.b1, self.w2, self.b2)

        # activations to display under nodes
        acts = {
            "input": self.xrow,
            "hidden": h_out.flatten(),
            "output": o.flatten()
        }

        pred = int(o > 0.5)
        self.info.config(
            text=f"Expected: {int(self.ytrue)}  Output: {o[0, 0]:.3f}  Pred: {pred}"
        )
        self.draw_network(acts)


# --- Pick a test sample to visualize (if GUI is needed) ---
row = int(input(f"Pick test row {test_idx[0]}-{test_idx[-1]}: "))

if row in test_idx:
    xrow = X_test.loc[row].values
    ytrue = y_test.loc[row]

    root = tk.Tk()
    root.title("Neural Network Viewer")
    NNViewer(root, w1, b1, w2, b2, xrow, ytrue)
    root.mainloop()
else:
    print("Invalid row")
