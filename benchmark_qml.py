"""Train hybrid and classical models, print accuracies, save plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from data_loader import load
from hybrid_net import HybridNet, train, accuracy

def confusion(y, pred, path, title):
    ConfusionMatrixDisplay.from_predictions(y, pred)
    plt.title(title); plt.savefig(path, dpi=120); plt.close()

def boundaries(net, X, y):
    """Quantum layer + output layer over the 2D latent space (2-qubit model)."""
    net.forward(X); z = net.cache[5]
    g = np.linspace(-np.pi, np.pi, 150); xx, yy = np.meshgrid(g, g)
    out = net.q.forward(np.c_[xx.ravel(), yy.ravel()])
    pred = (out @ net.p["W2"] + net.p["b2"]).argmax(1).reshape(xx.shape)
    plt.figure(); plt.contourf(xx, yy, pred, alpha=.3)
    plt.scatter(*z.T, c=y, s=12); plt.title("Decision boundary in latent space")
    plt.savefig("decision_boundaries.png", dpi=120); plt.close()

def run():
    plt.figure(figsize=(8, 4))
    for i, (n_classes, n_qubits) in enumerate([(2, 2), (4, 4)]):
        Xtr, Xte, ytr, yte = load(n_classes)
        plt.subplot(1, 2, i + 1)
        for name, quantum in [("hybrid", True), ("classical", False)]:
            net = HybridNet(n_qubits, n_classes, quantum)
            plt.plot(train(net, Xtr, ytr), label=name)
            print(f"{n_classes} classes | {name} | train {accuracy(net, Xtr, ytr):.1%} | test {accuracy(net, Xte, yte):.1%}")
            if quantum:
                hybrid = net
        plt.title(f"{n_classes} classes"); plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
        if n_classes == 2:
            binary = (hybrid, Xte, yte)
        else:
            multi = (hybrid, Xte, yte)
    plt.tight_layout(); plt.savefig("hybrid_loss_curve.png", dpi=120); plt.close()
    boundaries(*binary)
    for (net, X, y), path, title in [(binary, "confusion_matrix_binary.png", "Digits 0-1"),
                                     (multi, "confusion_matrix_4class.png", "Digits 0-3")]:
        confusion(y, net.forward(X).argmax(1), path, title)
    X, y = multi[1], multi[2]
    ConfusionMatrixDisplay.from_predictions(y, multi[0].forward(X).argmax(1), normalize="true")
    plt.title("Digits 0-3 (normalized)"); plt.savefig("confusion_matrix.png", dpi=120); plt.close()
