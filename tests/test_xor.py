import pytest
from neuralcore.xor import train_xor

def test_xor_training():
    _, report = train_xor()
    assert report["accuracy"] == 1.0
    assert report["final_loss"] < .03
    assert report["final_loss"] < report["initial_loss"]

def test_bad_epochs():
    with pytest.raises(ValueError):
        train_xor(0)
