# Experiment 7: guess handwritten 3s and 8s from photos or scans.
# Put your pictures (.jpg, .jpeg or .png) in the folder my_digits/ at the top of the repo.
# The vote is the LP-optimal vote on the training matrix. Each picture is turned into 8x8 numbers
# (src/zsboost/preprocess.py), the 128 stumps vote on it, and the sign of the total decides.
# Needs Pillow:  pip install pillow
# Run from the repo root:
#   PYTHONPATH=src python experiments/07_predict_my_digit.py          (every picture in my_digits/)
#   PYTHONPATH=src python experiments/07_predict_my_digit.py --demo   (checks the pipeline on the test images)
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from zsboost.lp import solve_lp
from zsboost.stumps import stump_predictions
from zsboost.preprocess import image_to_digit

M=np.load("results/data/M_train.npy")
gamma,p,q=solve_lp(M)     # the best vote: one weight for each of the 128 stumps

def predict(x):
    # x: 64 numbers (0..16). The score is between -1 and +1: positive means 8, negative means 3.
    # A bigger |score| means the stumps agree more. (A score of exactly 0 is counted as 8, as in metrics.py.)
    score=float((stump_predictions(x.reshape(1,64))@p)[0])
    return (1 if score>=0 else -1),score

def show(grid):
    # what the stumps see: # = pixel at least 8 (the stump threshold), . = below 8
    for row in grid:
        print(" ".join("#" if v>=8 else "." for v in row))

def demo():
    # draw each of the 108 test images as a 200x200 picture, send it through the same pipeline,
    # and count how often the answer is right (the direct accuracy on the numbers is 0.963)
    X=np.load("results/data/X_test.npy")
    y=np.load("results/data/y_test.npy")
    right=0
    for x,label in zip(X,y):
        img=Image.fromarray((255-x.reshape(8,8)*255/16).astype(np.uint8)).resize((200,200),Image.BICUBIC)
        pred,score=predict(image_to_digit(img).reshape(64))
        right+=(pred==label)
    print("pipeline accuracy on",len(y),"test images drawn as pictures:",round(right/len(y),4))

if len(sys.argv)>1 and sys.argv[1]=="--demo":
    demo()
else:
    folder=Path("my_digits")
    if not folder.is_dir():
        print("Folder my_digits/ not found. Make it at the top of the repo and put your pictures in it.")
        sys.exit()
    files=sorted(f for f in folder.iterdir() if f.suffix.lower() in (".jpg",".jpeg",".png"))
    if not files:
        print("No .jpg, .jpeg or .png pictures in my_digits/.")
        sys.exit()
    results=[]
    for f in files:
        grid=image_to_digit(Image.open(f))
        pred,score=predict(grid.reshape(64))
        print("=====",f.name)
        print("What the stumps see (# = pixel >= 8):")
        show(grid)
        print("score:",round(score,3),"(positive = 8, negative = 3)")
        print("prediction:",8 if pred==1 else 3)
        print()
        results.append((f.name,8 if pred==1 else 3,score))
    print("Summary")
    for name,digit,score in results:
        print("  %-20s -> %d   (score %+.3f)"%(name,digit,score))