"""
This is the display script that generates and saves the frames into an existing folder called frames.
"""
import matplotlib.pyplot as pl
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection

import numpy as np
import scipy as sp

PASSIVE = 0
ACTIVE = 1

class DisplayDiscs(object):
    def __init__(self, sim):
        """
        Display the current configuration of particles using mpl patches.
        Parameters:
        -----------
        sim : `Moshpit' object
            the simulation / particle configuration to display
        """

        self.fig = pl.figure(figsize=(6,6))
        self.ax = self.fig.add_axes([0,0,1,1])

        x,y = sim.pos.T
        rad = sim.rad
        box = sim.box
        typ = sim.typ

        self.ax.set_xlim(0, box[0])
        self.ax.set_ylim(0, box[1])
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.grid(b=False, which='both', axis='both')

        color_func = lambda t: '#222222' if t == PASSIVE else '#DD0000'
        colors = map(color_func, typ)

        self.patches = [Circle((i,j), s, ec=None, fc=c, alpha=0.75) for i,j,s,c in zip(x,y,rad,colors)]
        [self.ax.add_patch(p) for p in self.patches]

        
    def update(self, sim):
            """ Update the display with the simulation and save to a folder called frames"""
            self.fig = pl.figure(figsize=(6,6))
            self.ax = self.fig.add_axes([0,0,1,1])

            x,y = sim.pos.T 
            rad = sim.rad
            box = sim.box
            typ = sim.typ

            self.ax.set_xlim(0, box[0])
            self.ax.set_ylim(0, box[1])
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.ax.grid(b=False, which='both', axis='both')

            color_func = lambda t: '#222222' if t == PASSIVE else '#DD0000'
            colors = map(color_func, typ)

            self.patches = [Circle((i,j), s, ec=None, fc=c, alpha=0.75) for i,j,s,c in zip(x,y,rad,colors)]
            [self.ax.add_patch(p) for p in self.patches]

            self.fig.savefig(f'frames/frame_{sim.time}.png', dpi=150)
            pl.close(self.fig)

