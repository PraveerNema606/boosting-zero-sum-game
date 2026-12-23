import numpy as np
from PIL import Image

def image_to_digit(img):
    """
    Turn a picture of one handwritten digit into the 64 numbers the model expects.
    The scikit-learn digits are 8x8 grids with values 0..16, where the INK is the high
    value and the empty paper is 0. This function does the same to any picture:
      0. if the background is transparent, put the picture on white paper first
      1. grayscale, and flip it if the ink is dark on light paper (so ink becomes high)
      2. scale so the darkest ink is 1 and the paper is 0
      3. crop to the digit and centre it in a square (the dataset digits fill the whole height)
      4. shrink to 8x8 by averaging, then scale so the strongest pixel is 16
    img is a PIL image. Returns an (8,8) array.
    """
    if img.mode in ("RGBA","LA","P"):             # transparent background: put the picture on white paper first
        img=img.convert("RGBA")
        paper=Image.new("RGBA",img.size,(255,255,255,255))
        img=Image.alpha_composite(paper,img)
    a=np.asarray(img.convert("L"),dtype=float)
    if a.mean()>127:
        a=255-a
    a=a-a.min()
    if a.max()==0:
        raise ValueError("The image is blank.")
    a=a/a.max()
    ys,xs=np.where(a>0.2)                       # pixels that are ink
    a=a[ys.min():ys.max()+1,xs.min():xs.max()+1]
    h,w=a.shape
    side=max(h,w)                               # square box; a narrow digit is centred sideways
    canvas=np.zeros((side,side))
    top=(side-h)//2
    left=(side-w)//2
    canvas[top:top+h,left:left+w]=a
    small=Image.fromarray((canvas*255).astype(np.uint8)).resize((8,8),Image.BOX)
    small=np.asarray(small,dtype=float)
    return np.rint(small/small.max()*16)