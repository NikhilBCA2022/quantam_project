"""Batched statevector layer: ZZ feature map + RealAmplitudes(reps=1), outputs <Z_i>."""
import numpy as np

class QuantumLayer:
    def __init__(self, n, rng):
        self.n = n
        self.w = rng.normal(0, 0.1, 2 * n)             # near-zero init
        idx = np.arange(2 ** n)
        self.b = (idx[:, None] >> np.arange(n - 1, -1, -1)) & 1
        h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        self.H = self._kron([h] * n)
        self.cx = [idx ^ (self.b[:, q] << (n - 2 - q)) for q in range(n - 1)]

    @staticmethod
    def _kron(gates):
        U = np.eye(1)
        for g in gates:
            U = np.kron(U, g)
        return U

    def _ry(self, angles):
        return self._kron([np.array([[np.cos(a / 2), -np.sin(a / 2)],
                                     [np.sin(a / 2),  np.cos(a / 2)]]) for a in angles])

    def forward(self, x, w=None):                      # x: (batch, n)
        w = self.w if w is None else w
        b = self.b
        phase = 2 * x @ b.T
        for i in range(self.n - 1):
            pair = 2 * (np.pi - x[:, i]) * (np.pi - x[:, i + 1])
            phase = phase + pair[:, None] * (b[:, i] ^ b[:, i + 1])
        s = self.H[:, 0] * np.exp(1j * phase)          # H then phases
        s = s @ self._ry(w[:self.n]).T
        for perm in self.cx:
            s = s[:, perm]
        s = s @ self._ry(w[self.n:]).T
        return (np.abs(s) ** 2) @ (1 - 2 * b)          # <Z_i>

    def backward(self, x, grad_out, eps=1e-5):
        # weights: parameter-shift rule (exact)
        gw = np.zeros_like(self.w)
        for k in range(len(self.w)):
            d = np.zeros_like(self.w); d[k] = np.pi / 2
            gw[k] = np.sum(grad_out * (self.forward(x, self.w + d) - self.forward(x, self.w - d)) / 2)
        # inputs: central differences (each feature drives several gates)
        gx = np.zeros_like(x)
        for k in range(self.n):
            d = np.zeros(self.n); d[k] = eps
            gx[:, k] = np.sum(grad_out * (self.forward(x + d) - self.forward(x - d)), 1) / (2 * eps)
        return gx, gw
