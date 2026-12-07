"""The variational quantum circuit shared by every quantum method.

Per layer: encode (RY of each input angle), trainable rotations (RY, RZ on every
qubit), entangle (CNOT brick wall: pairs (0,1),(2,3),... then (1,2),...,(n-1,0),
i.e. ring connectivity at depth 2; at 2 qubits this is CNOT(0,1) then CNOT(1,0)).
With re-uploading the inputs are encoded again in every layer.
"""

import pennylane as qml
import torch


def to_angles(z):
    """Map features to rotation angles in (-pi, pi)."""
    return torch.pi * torch.tanh(z)


def make_circuit(n_qubits, n_layers, measure, entangle=True, reupload=True, per_layer=False):
    """measure="state": full statevector (2^n amplitudes); "z": n Pauli-Z expectations.
    per_layer=True: angles has shape (batch, n_layers, n_qubits) and layer l reads its
    own slice, so n qubits take n * n_layers input features."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(angles, theta):
        for l in range(n_layers):
            if l == 0 or reupload:
                for w in range(n_qubits):
                    qml.RY(angles[..., l, w] if per_layer else angles[..., w], wires=w)
            for w in range(n_qubits):
                qml.RY(theta[l, w, 0], wires=w)
                qml.RZ(theta[l, w, 1], wires=w)
            if entangle:
                for w in range(0, n_qubits - 1, 2):
                    qml.CNOT(wires=[w, w + 1])
                for w in range(1, n_qubits, 2):
                    qml.CNOT(wires=[w, (w + 1) % n_qubits])
        if measure == "state":
            return qml.state()
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return circuit


def circuit_specs(model):
    """Gate count, depth and CNOT count of a quantum model's circuit."""
    shape = (1, model.n_layers, model.width) if model.per_layer else (1, model.width)
    r = qml.specs(model.circuit)(torch.zeros(shape), model.theta.detach())["resources"]
    return {"qubits": model.width, "gates": int(r.num_gates), "depth": int(r.depth),
            "two_qubit_gates": int(r.gate_types.get("CNOT", 0))}
