import numpy as np
from Model.weigh_initialize import weight_initialization
from Model.forward import forward , backward


x = np.random.randn(3,5)
y = np.random.rand(3,10)
lr = .01
w1  = weight_initialization(5,512)
w2  = weight_initialization(512,10)
b1  = weight_initialization(1,512)
b2  = weight_initialization(1,10)


old_w = w1
for i in range(60):

    z2 , a2 , z1 , a1 = forward(x, w1 , b1 , w2 , b2)
    
    dl_dw2 , dl_dw1 , dl_db2 , dl_db1 = backward(z2 , y ,z1 , a1 , w2 , x )

    w1 -= lr*dl_dw1
    b1 -= lr*dl_db1
    w2 -= lr*dl_dw2
    b2 -= lr*dl_db2

    print(dl_dw1)
    print(w1)
    print(w1 - old_w)
    print(f"{"*" * 50}")




# print(dl_dw1.shape)
# print(dl_dw2.shape)

# print(dl_db1.shape)
# print(dl_db2.shape)



