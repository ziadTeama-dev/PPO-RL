import numpy as np
from Model.relu import relu , dervative_relu
from Model.softmax import softmax
from Model.weigh_initialize import weight_initialization

def forward(x : np.array, 
            w1: np.array,
            b1: np.array, 
            w2: np.array,
            b2: np.array) -> np.array:

    # assume x with shape (3,5) , (5,312)
    A1 = np.dot(x , w1) + b1  # => (3 , 312)
    z1 = relu(A1)
    A2 = np.dot(z1 , w2) + b2  # => (3 , 10)
    z2 = softmax(A2)

    return z2 , A2 , z1 , A1


def backward(prediction , target , z1 , A1, w2 , x) -> np.array :
    dl_dy = prediction - target # => (3 , 10)
    dl_dw2 = z1.T.dot(dl_dy) # (312,3) @ (3,10) => (312,10)
    dl_db2 = np.sum(dl_dy , axis= 0 , keepdims=True)
    dl_dy = dl_dy.dot(w2.T) # (3,10) @ (10,312) => (3,312)
    dl_dy = dervative_relu(A1) * dl_dy 
    dl_dw1 = x.T.dot(dl_dy) # (5,3) @ (3 , 312)  => (5, 312)
    dl_db1 = np.sum(dl_dy , axis= 0,keepdims=True)
    return dl_dw2 , dl_dw1 , dl_db2 , dl_db1 



    
# x = np.random.randn(3,5)
# y = np.random.rand(3,10)
# weight 
# w1  = weight_initialization(5,312)
# w2  = weight_initialization(312,10)
# b1  = weight_initialization(1,312)
# b2  = weight_initialization(1,10)

# z2 , a2 , z1 , a1 = forward(x, w1 , b1 , w2 , b2)

# dl_dw2 , dl_dw1 , dl_db2 , dl_db1 = backward(z2 , y ,z1 , a1 , w2 , x )

# print(dl_dw1.shape)
# print(dl_dw2.shape)
# print(dl_db1.shape)
# print(dl_db2.shape)



