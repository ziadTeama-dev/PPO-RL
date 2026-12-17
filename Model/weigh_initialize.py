import numpy as np


def weight_initialization(input_size:int  , hidden_size: int) -> np.array:
    # devide on the hidden size should help making the gradiant stable
    weight = np.random.randn(input_size , hidden_size) * 1/hidden_size

    return weight