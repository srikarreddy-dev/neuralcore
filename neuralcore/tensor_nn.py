"""Vectorized layers, stable classification loss and immutable parameter updates."""
import numpy as np
from .tensor import Tensor

class Dense:
    def __init__(self, inputs, outputs, *, seed=0):
        if not 1 <= inputs <= 4096 or not 1 <= outputs <= 4096:
            raise ValueError("invalid layer shape")
        rng = np.random.default_rng(seed)
        bound = np.sqrt(6 / (inputs + outputs))
        self.weight = Tensor(rng.uniform(-bound, bound, (inputs, outputs)))
        self.bias = Tensor(np.zeros(outputs))

    def __call__(self, x):
        return x @ self.weight + self.bias

    def parameters(self):
        return [self.weight, self.bias]

    def replace(self, params):
        self.weight, self.bias = params

class MLP:
    def __init__(self, widths, *, seed=0):
        if len(widths) < 2 or len(widths) > 16:
            raise ValueError("expected 2..16 widths")
        self.layers = [Dense(a,b,seed=seed+i) for i,(a,b) in enumerate(zip(widths,widths[1:]))]

    def __call__(self, x):
        x = Tensor.wrap(x)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i != len(self.layers)-1:
                x = x.tanh()
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def replace(self, arrays):
        old = self.parameters()
        if len(arrays) != len(old):
            raise ValueError("parameter count mismatch")
        new = [Tensor(x) for x in arrays]
        if any(a.data.shape != b.data.shape for a,b in zip(old,new)):
            raise ValueError("parameter shape mismatch")
        for i,layer in enumerate(self.layers):
            layer.replace(new[2*i:2*i+2])

def cross_entropy(logits, labels):
    """Mean softmax cross entropy for matrix logits and integer class labels."""
    logits = Tensor.wrap(logits)
    scores = logits.data
    labels = np.asarray(labels)
    if scores.ndim != 2 or not all(scores.shape) or labels.shape != (scores.shape[0],):
        raise ValueError("invalid logits/labels shape")
    if labels.dtype.kind not in "iu" or np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError("invalid class labels")
    labels = labels.astype(np.intp, copy=True)
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    total = exp.sum(axis=1, keepdims=True)
    probs = exp / total
    rows = np.arange(len(labels))
    loss = (np.log(total[:,0]) - shifted[rows, labels]).mean()
    probs[rows, labels] -= 1
    def backward(g):
        logits.grad += g * probs / len(labels)
    return Tensor(loss, (logits,), backward)

class Adam:
    """Adam state belongs to a fixed model; each step replaces leaf tensors."""
    def __init__(self, model, lr=.01):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("invalid learning rate")
        self.model, self.lr, self.t = model, lr, 0
        self.m = [np.zeros_like(p.data) for p in model.parameters()]
        self.v = [np.zeros_like(p.data) for p in model.parameters()]

    def step(self):
        params = self.model.parameters()
        if any(not np.isfinite(p.grad).all() for p in params):
            raise ValueError("non-finite gradient")
        t = self.t+1
        m = [.9*a+.1*p.grad for a,p in zip(self.m,params)]
        v = [.999*a+.001*p.grad**2 for a,p in zip(self.v,params)]
        new = [p.data-self.lr*(a/(1-.9**t))/(np.sqrt(b/(1-.999**t))+1e-8)
               for p,a,b in zip(params,m,v)]
        self.model.replace(new)
        self.m,self.v,self.t = m,v,t
