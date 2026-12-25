# Hybrid Quantum-Classical Neural Network (digit classification)

CNN front-end, parameterized quantum layer, linear output, trained end to end with Adam.

Differences from the handbook: written in NumPy (not PyTorch/Qiskit), uses scikit-learn
8x8 digits (not MNIST), ideal simulator only (no noise test).
Quantum weight gradients use parameter shift; input gradients use central differences.

## Run
    pip install numpy scikit-learn matplotlib
    python main.py

## Files
`data_loader.py` data, `quantum_layer.py` circuit, `hybrid_net.py` network and training,
`benchmark_qml.py` experiments and plots, `main.py` entry point.

## Results (one 75/25 split, seed 42)
| Task | Model | Parameters | Test accuracy |
|---|---|---|---|
| Digits 0-1 | Hybrid | 180 | 100% |
| Digits 0-1 | Classical | 180 | 100% |
| Digits 0-3 | Hybrid | 328 | 97.2% |
| Digits 0-3 | Classical | 336 | 100% |

The classical model ties or beats the hybrid, so no quantum advantage is shown.
