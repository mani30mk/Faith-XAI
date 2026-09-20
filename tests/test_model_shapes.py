"""
tests/test_model_shapes.py
Validates model architecture input/output shapes and sigmoid output bounds.
"""
import numpy as np
from src.model import build_model

def test_model_input_output_shapes():
    model = build_model(input_shape=15)
    batch_size = 8
    dummy_input = np.random.randn(batch_size, 15).astype(np.float32)
    
    output = model.predict(dummy_input, verbose=0)
    assert output.shape == (batch_size, 1)
    # Output must strictly lie in [0, 1] due to sigmoid activation
    assert np.all(output >= 0.0)
    assert np.all(output <= 1.0)
