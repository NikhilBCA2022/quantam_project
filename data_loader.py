"""8x8 handwritten digits from scikit-learn (offline stand-in for MNIST)."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def load(n_classes, seed=42):
    d = load_digits(n_class=n_classes)
    X = d.images[:, None] / 16.0                      # (N, 1, 8, 8) in [0, 1]
    return train_test_split(X, d.target, test_size=0.25, stratify=d.target, random_state=seed)
