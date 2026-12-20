"""项目适配版：稀疏求解工具箱原去趋势方程。"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
def detrend(x,l):
    n=len(x)
    d=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    x=np.asarray(x).reshape(-1,1)
    return x-spsolve(sparse.eye(n)+l*l*(d.T@d),x.ravel())[:,None]
