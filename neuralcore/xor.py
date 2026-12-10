"""Small reproducible multilayer XOR experiment; no external data or model."""
from .nn import Linear, Sequential, SGD, mse_loss

SAMPLES = (([0., 0.], 0.), ([0., 1.], 1.), ([1., 0.], 1.), ([1., 1.], 0.))


def train_xor(epochs: int = 1200, seed: int = 7):
    if not 1 <= epochs <= 10000:
        raise ValueError("epochs must be between 1 and 10000")
    model = Sequential(Linear(2, 4, seed=seed), Linear(4, 1, activation=None, seed=seed+1))
    optimizer = SGD(model.parameters(), learning_rate=0.1)

    def loss():
        return mse_loss([model(x)[0] for x, _ in SAMPLES], [y for _, y in SAMPLES])

    initial = loss().data
    for _ in range(epochs):
        current = loss()
        current.backward()
        optimizer.step()
        optimizer.zero_grad()
    predictions = [model(x)[0].data for x, _ in SAMPLES]
    return model, {"initial_loss": initial, "final_loss": loss().data,
                   "predictions": predictions,
                   "accuracy": sum((p >= .5) == bool(y) for p, (_, y) in zip(predictions, SAMPLES))/4}


if __name__ == "__main__":
    import json
    print(json.dumps(train_xor()[1], indent=2))
