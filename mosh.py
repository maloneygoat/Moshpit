"""
This script is used to run the simulation with desired vaules.
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as pl
from math import sqrt
import numpy as np
import matplotlib as mpl
mpl.rcParams['agg.path.chunksize'] = 10000 


import sys
sys.path.append('../src/')
 

import moshpit
import display
# def __init__(self, N=10, phi=0.94, fraction=0.25, u=1, epsilon=23, flock = 1, sigma = 0.4, T=1, dt=1e-2, v0=1.0, r0 = 1)
sim = moshpit.Moshpit(N=1064, phi= 1, fraction = 0.15, u = 1, epsilon = 100, flock = 0.8, sigma = 1.25, T=1, dt = 0.01)
sim.init_circle()
sim.step(10000, 20, display.DisplayDiscs(sim))
