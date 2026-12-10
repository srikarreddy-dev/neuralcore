"""Seeded XOR classification experiment using vectorized training."""
import json
import time
import numpy as np
from .tensor_nn import MLP, Adam, cross_entropy

def train(epochs=400):
    if not 1<=epochs<=10000:
        raise ValueError("invalid epoch count")
    x=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=float)
    y=np.array([0,1,1,0])
    model=MLP([2,8,2],seed=42)
    opt=Adam(model,.03)
    initial=float(cross_entropy(model(x),y).data)
    start=time.perf_counter()
    for _ in range(epochs):
        loss=cross_entropy(model(x),y)
        loss.backward()
        opt.step()
    final=float(cross_entropy(model(x),y).data)
    accuracy=float(np.mean(model(x).data.argmax(axis=1)==y))
    return model,{"seed":42,"epochs":epochs,"initial_loss":initial,"final_loss":final,
                  "accuracy":accuracy,"elapsed_ms":(time.perf_counter()-start)*1000}

if __name__=="__main__":
    print(json.dumps(train()[1]))
