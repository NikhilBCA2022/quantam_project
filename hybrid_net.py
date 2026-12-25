"""Conv -> ReLU -> pool -> linear -> pi*tanh -> (quantum | classical) -> linear."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from quantum_layer import QuantumLayer

class HybridNet:
    def __init__(self, n_qubits, n_classes, quantum=True, seed=42):
        rng = np.random.default_rng(seed)
        self.q = QuantumLayer(n_qubits, rng) if quantum else None
        self.p = {"conv": rng.normal(0, 0.3, (4, 3, 3)), "cb": np.zeros(4),
                  "W1": rng.normal(0, 0.1, (64, n_qubits)), "b1": np.zeros(n_qubits),
                  "W2": rng.normal(0, 0.5, (n_qubits, n_classes)), "b2": np.zeros(n_classes)}
        if quantum:
            self.p["qw"] = self.q.w
        else:                                          # classical baseline layer
            self.p["Wc"] = rng.normal(0, 0.5, (n_qubits, n_qubits))

    def forward(self, X):
        p = self.p
        win = sliding_window_view(np.pad(X[:, 0], ((0, 0), (1, 1), (1, 1))), (3, 3), axis=(1, 2))
        conv = np.einsum("nhwij,fij->nfhw", win, p["conv"]) + p["cb"][None, :, None, None]
        act = np.maximum(conv, 0)
        N = len(X)
        blocks = act.reshape(N, 4, 4, 2, 4, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, 4, 4, 4, 4)
        flat = blocks.max(-1).reshape(N, -1)
        t = np.tanh(flat @ p["W1"] + p["b1"])
        z = np.pi * t
        out = self.q.forward(z) if self.q else np.tanh(z @ p["Wc"])
        logits = out @ p["W2"] + p["b2"]
        self.cache = (win, conv, blocks, flat, t, z, out)
        return logits

    def loss_and_grads(self, X, y):
        p, logits = self.p, self.forward(X)
        win, conv, blocks, flat, t, z, out = self.cache
        N = len(X)
        e = np.exp(logits - logits.max(1, keepdims=True)); prob = e / e.sum(1, keepdims=True)
        loss = -np.mean(np.log(prob[np.arange(N), y] + 1e-12))
        d = prob; d[np.arange(N), y] -= 1; d /= N
        g = {"W2": out.T @ d, "b2": d.sum(0)}
        do = d @ p["W2"].T
        if self.q:
            dz, g["qw"] = self.q.backward(z, do)
        else:
            dc = do * (1 - out ** 2)
            g["Wc"] = z.T @ dc; dz = dc @ p["Wc"].T
        dl = dz * np.pi * (1 - t ** 2)
        g["W1"], g["b1"] = flat.T @ dl, dl.sum(0)
        dflat = (dl @ p["W1"].T).reshape(N, 4, 4, 4)
        mask = blocks == blocks.max(-1, keepdims=True)  # route grad to max pixel
        mask = mask / mask.sum(-1, keepdims=True)
        dact = (mask * dflat[..., None]).reshape(N, 4, 4, 4, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, 4, 8, 8)
        dconv = dact * (conv > 0)
        g["conv"] = np.einsum("nfhw,nhwij->fij", dconv, win)
        g["cb"] = dconv.sum((0, 2, 3))
        return loss, g
import numpy as np

def accuracy(net, X, y):
    return np.mean(net.forward(X).argmax(1) == y)

def train(net, X, y, epochs=20, lr=0.02, batch=16, seed=42):
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in net.p.items()}
    v = {k: np.zeros_like(a) for k, a in net.p.items()}
    step, history = 0, []
    for _ in range(epochs):
        order, losses = rng.permutation(len(X)), []
        for i in range(0, len(X), batch):
            j = order[i:i + batch]
            loss, g = net.loss_and_grads(X[j], y[j])
            losses.append(loss); step += 1
            for k in net.p:                             # Adam, in place
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                net.p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        history.append(np.mean(losses))
    return history
