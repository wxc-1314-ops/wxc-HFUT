"""Three RGB patches + image-space motion. All coordinates use the existing face box."""
import cv2
import numpy as np

# Same relative patches as POS_D2_Panel, without a second independent face search.
REGIONS=((.28,.12,.72,.29),(.18,.51,.40,.71),(.60,.51,.82,.71))

def sample_regions(img,box):
    x,y,r,b=box
    w,h=r-x,b-y
    values=[]
    for u,v,s,t in REGIONS:
        tile=img[y+int(h*v):y+int(h*t),x+int(w*u):x+int(w*s)]
        if not tile.size:return None
        values.extend(cv2.mean(tile)[:3][::-1])
    return np.array([*values,x+w*.5,y+h*.5,w,h],float)
