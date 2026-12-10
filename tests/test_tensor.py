import numpy as np
import pytest
from neuralcore.tensor import Tensor

def test_broadcast_and_shared_edges():
    x=Tensor([[1,2],[3,4]])
    b=Tensor([2,3])
    y=((x*b)+(x*b)).sum()
    y.backward()
    np.testing.assert_allclose(x.grad, [[4,6],[4,6]])
    np.testing.assert_allclose(b.grad,[8,12])
    y.backward()
    np.testing.assert_allclose(b.grad,[8,12])

def test_matrix_gradients():
    x=np.array([[.2,.4],[.6,.8]])
    w=np.array([[.3,-.2],[.5,.7]])
    a,b=Tensor(x),Tensor(w)
    loss=(a@b).tanh().mean()
    loss.backward()
    for i in range(2):
        for j in range(2):
            plus=w.copy(); minus=w.copy()
            plus[i,j]+=1e-6; minus[i,j]-=1e-6
            numerical=(np.tanh(x@plus).mean()-np.tanh(x@minus).mean())/2e-6
            assert b.grad[i,j]==pytest.approx(numerical,abs=1e-8)

def test_validation():
    a=Tensor([1,2])
    with pytest.raises(ValueError): a.backward()
    with pytest.raises(ValueError): a.backward([1])
    with pytest.raises(ValueError): Tensor([np.nan])
    a.backward([3,4])
    np.testing.assert_array_equal(a.grad,[3,4])
    with pytest.raises(ValueError): a.data[0]=10
