from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np
import os

"""  The data is a collection of 1797 tiny pictures of handwritten digits (0 to 9).
Each picture is an 8x8 grid of squares called pixels.
Each pixel has a brightness number from 0 (dark) to 16 (brightest).
X = the pictures. A table with 1797 rows (one per picture)
    and 64 columns (one per pixel, since 8x8=64).
    One row of X = one picture written as 64 brightness numbers.
y = the answer key. A list of 1797 numbers, one per picture,
    saying which digit (0 to 9) that picture really shows.
Why we print: to check the data loaded properly and the sizes are what we expect  """

# STEP 1
X,y=load_digits(return_X_y=True)
print(X.shape)  # (1797,64), which is 1797 pictures and each picture is 8 x 8 grid, of 64 pixels, each having a number b/w 0 to 16
print(y.shape)  # (1797,), which is the answer key, what each picture actually is
print(X[0])     # the row of 64 numbers eahc b/w 0 to 16 representing the first image, i.e.0
print(y[0])     # the digit 0, i.e. the first image in X is the digit 0

# STEP 2
keep=(y==3)|(y==8)  # Now we keep only those images which represent 3 or 8, filter them out
X=X[keep]
y=y[keep]
print(X.shape)
print(y.shape)
print((y==3).sum(),(y==8).sum())  # Number of images representing 3, Number of images representing 8

# STEP 3
y=np.where(y==8,1,-1) # Now convert to +1,-1 i.e images representing 8 are represented by +1 else -1.
print(np.unique(y))

# STEP 4
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,random_state=0,stratify=y) # random_state --> fixed shuffle, so every run and every teammate gets the same split
print(Xtr.shape,Xte.shape)  # expect (249, 64) (108, 64); 249+108=357,  i.e 249 training images and 108 test images, sum=357, nothing lost
print((ytr==1).sum(),(ytr==-1).sum())  # expect 121 128: number of 8s and 3s in training, stratify y ensures arounf 51% 3's and 49% 8's in training set

# STEP 5
S=np.where(Xtr>=8,1,-1) #   Xtr has 249 rows and 64 columns, now make the stump row, i.e returns +1 if pixel value >=8 o/w -1.
print(S.shape)
print(np.unique(S))  # S has same shape as Xtr but now only +1/-1 exists in S.

""" Till now we wrote 8 as +1 in y, and a bright pixel as +1 in Xtr's row, but now we dont know if bright pixel corresponds to a 3 or a 8
so we add the twin 64 columns at the end of S to get another matrix named H. This H has our 128 stumps + 249 training images"""
H=np.hstack([S,-S])
print(H.shape)  # 249 rows but 128 columns, i.e we append -S to S 
print(np.array_equal(H[:,:64],-H[:,64:])) # sanity check, if twins built correctly,H[:,:64] is all rows +the first 64 columns,-H[:,64:]is all rows+ next 64 columns flipped back

# STEP 6
# ytr[:,None] stands the list of true answers upright as a column,Multiplying each row of H by that picture's true answer gives:
# +1 if the stump's guess matched the answer (right), -1 if it did not (wrong).
M=ytr[:,None]*H 
M=M.astype(float)
print(M.shape)
print(np.unique(M))

acc=(M==1).mean(axis=0) 
# (M==1) is True where the stump was right, .mean(axis=0) averages down each column, giving the fraction of pictures each stump got right (its training accuracy).
print(acc.max(),acc.argmax(),acc.min()) # best stump's accuracy, its column number, worst stump's accuracy

# STEP 7 (SANITY CHECK)
const=[k for k in range(64) if Xtr[:,k].max()<8] # The columns that never light up, max pixel no. <8
print(len(const),const)

p=np.ones(128)/128
margins=M@p # First we check if assigning equal prob i.e. 1/128 to each stump and them M * p should give every margin as zero as every stump has a twin so net avg for each picture should be zero.
print(np.abs(margins).max()<1e-12)

# STEP 8 
os.makedirs("data",exist_ok=True)
np.save("data/M_train.npy",M)
np.save("data/y_train.npy",ytr)
np.save("data/X_train.npy",Xtr)
np.save("data/X_test.npy",Xte)
np.save("data/y_test.npy",yte)

M2=np.load("data/M_train.npy")
print(M2.shape,np.array_equal(M,M2))

note="""M_train.npy: the matrix M, shape (249,128), entries -1/+1. Rows = training pictures, columns = stumps.
Columns 0-63: stump "pixel k >= 8 gives +1". Columns 64-127: their twins (the opposite).
y_train.npy / y_test.npy: labels, +1 = digit 8, -1 = digit 3.
X_train.npy / X_test.npy: pixel brightness 0-16, shapes (249,64) and (108,64).
Split: train_test_split(test_size=0.3,random_state=0,stratify=y).
Constant stumps: 17 pixels are never >=8 in training, so 34 constant stumps.
"""
with open("data/README.txt","w") as f:
    f.write(note)