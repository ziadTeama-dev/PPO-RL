import numpy as np

def softmax(x : np.array) -> np.array:
    """
    This function take the x and turn it into prob (0 ~ 1)\n
    based on this equation => \n
    e^x / sum 1-n(e^x)
    """

    output = np.e ** x
    output /= np.sum(output , axis=-1 , keepdims= True) 
    return output







# test
# print(np.e)
# z = np.random.randn(2,5)

# logits = softmax(z)


# print(logits)