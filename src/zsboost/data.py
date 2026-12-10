import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def load_digits_38(seed=0,test_size=0.3):
    """
    Load the sklearn digits dataset and keep only the digits 3 and 8.

    Labels are changed to y=-1 for a 3 and y=+1 for an 8, as the game needs.
    The split into train and test is stratified, so both parts keep the same
    share of 3s and 8s; the seed makes the split reproducible.
    Returns (X_train, X_test, y_train, y_test). With the defaults this is
    249 training images and 108 test images, each with 64 pixels.
    """
    X,y=load_digits(return_X_y=True)
    keep=(y==3)|(y==8)         # throw away every other digit
    X,y=X[keep],y[keep]
    y=np.where(y==8,1,-1)      # 8 -> +1, 3 -> -1
    return train_test_split(X,y,test_size=test_size,random_state=seed,stratify=y)
