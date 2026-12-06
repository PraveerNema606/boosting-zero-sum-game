import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def load_digits_38(seed=0,test_size=0.3):
    X,y=load_digits(return_X_y=True)
    keep=(y==3)|(y==8)
    X,y=X[keep],y[keep]
    y=np.where(y==8,1,-1)
    return train_test_split(X,y,test_size=test_size,random_state=seed,stratify=y)