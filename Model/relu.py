import numpy as np

def relu(x : np.array) -> np.array :
    """
    This function take x as an input then return \n
    x based on this equation =>\n
     x > 0 : x \n
     otherwize \n
     x <=  0 : 0
    """
    return np.where( x > 0 , x , 0)

def dervative_relu(x : np.array) -> np.array:
    """
    This function take x as an input then return \n
    x based on this equation =>\n
     x > 0 : 1 \n
     otherwize \n
     x <=  0 : 0
    """

    return np.where(x > 0 , 1 , 0)


