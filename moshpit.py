"""
This is where the magic happens. The simulation is generated, forces calculated and all the hard work is done.
"""

import display
import numpy as np
import scipy as sp
#from numba import jit
import math
PASSIVE = 0
ACTIVE = 1

import numpy as np
import scipy as sp

class Moshpit(object):
    def __init__(self, N=10, phi=0.94, fraction=0.25, u=1, epsilon=23, flock = 1, sigma = 0.4, T=1, dt=1e-2, v0=1.0, r0 = 1):
        """
        Creates particles in a random
        uniform (perhaps overlapping) distribution of particles inside a 2D box
        given a packing fraction

        Parameters:
        -----------
        N : integer [default: 1024]
            the number of particles in the simulation (radius 1)

        phi : float 
            packing fraction to use while initializing the particles

        fraction : float
            fraction of the population that is active [0,1]

        u : float
            damping parameter f = u v

        epsilon : float
            force constant for the soft-sphere potential f = epsilon (1-d/d_0)^{3/2}

        T : float
            temperature of the active participants

        dt : float
            timestep for the integrator

        v0 : float
            preferred speed for active mashers

        r0 : float > 0
            radius of active mashers, default is 1
 
        """
        self.radius = 1.0
        self.N = N
        self.phi = phi
        self.fraction = fraction
        self.u = u
        self.epsilon = epsilon
        self.flock = flock
        self.T = T
        self.v0 = v0
        self.sigma = sigma
        self.dt = dt
        self.time = 0
        self.r0 = r0
        self.R = 2 * self.r0
        self.R2 = self.R * self.R
        self.FR = 2 * self.R
        self.FR2 = self.FR * self.FR

        # find the box size based on the number of particles and packing fraction
        self.box_side = (0.9682) * (1/self.phi) * (self.N*np.pi*self.r0**2)**(1/2)
        self.box = np.array([self.box_side, self.box_side])

        self.init_random()

    def init_random(self):
        """
        Place the current particles into a stationary, random distribution with
        active and passive particles mixed randomly as well
        """
        self.pos = self.box[None,:]*np.random.rand(self.N,2)
        self.rad = self.radius*np.ones(self.N)
        self.vel = 0*self.pos
    
        # set the particle type randomly using uniform RNG
        self.typ = (np.random.rand(self.N) < self.fraction).astype('int')

    def init_circle(self):
        """
        Place the current particles into a stationary distribution in which
        active moshers are clustered in the centered in a circle in the simulation
        """
        self.init_random()

        # the radius of the circle given a given population fraction
        radius = np.sqrt(self.fraction * self.box_side**2 / np.pi)

        # need to find the particles in a circle of that size in the center
        # | pos - center | < radius
        self.typ = (np.sqrt(((self.pos-self.box/2)**2).sum(axis=-1)) < radius).astype('int')
        self.vel = (np.random.rand(self.N, 2) - 0.5) * (self.typ == ACTIVE)[:,None]


    def tick(self):
        """update the state of the simulation by one timestep"""
        self.time += 1

    def force_prop(self):
        """ Calculate the damping force u """
        v0 = self.v0 * (self.typ == ACTIVE)[:,None]
        vlen = np.sqrt((self.vel**2).sum(axis=-1))[:,None]

        return self.u * (v0 - vlen) * self.vel / (vlen + 1e-6)

    
    def force_noise(self):
        """ Calculate the effective force of the Langevin dynamics """
        coeff = np.sqrt(2*self.T*self.u/self.dt)

        return (coeff * np.random.normal(0.0, scale = self.sigma, size = self.pos.shape)* (self.typ == ACTIVE)[:,None])
    
    def force_neighbour(self):
        """ Calculate all the neighbour-neighbour forces, flocking and collision using neighbour list"""
        f = np.zeros_like(self.pos)
        w = np.zeros_like(self.pos)

        cutoff = max(np.sqrt(self.R2), np.sqrt(self.FR2))
        nside = int(self.box[0]/(cutoff))
        nside = nside if nside > 0 else 1

        cells = np.zeros((nside, nside, 30), dtype='int64')
        counts = np.zeros((nside, nside), dtype='int64')

        bfactor = nside / self.box[0]

        for i in range(self.N):
            ix = int(self.pos[i,0] * bfactor)
            iy = int(self.pos[i,1] * bfactor)

            p = counts[ix,iy]
            cells[ix,iy,p] = i
            counts[ix,iy] += 1
            
        for i in range(self.N):
            ix = int(self.pos[i,0] * bfactor)
            iy = int(self.pos[i,1] * bfactor)

            
            for nx in range(max(0,ix-1), min(ix+2, nside)):
                for ny in range(max(0,iy-1), min(iy+2, nside)):
                    for p in range(counts[nx,ny]):
                        ind = cells[nx,ny,p]

                        if ind > i:
                            x = self.pos[i,0] - self.pos[ind,0]
                            y = self.pos[i,1] - self.pos[ind,1]
                            distr = x*x + y*y
                            dist = np.sqrt(distr)

                            if distr < self.FR2 and self.typ[i] == 1 and self.typ[ind] == 1 and dist > 1e-6:
                                w[i][0] += self.vel[ind, 0]
                                w[i][1] += self.vel[ind, 1]
                                w[ind][0] += self.vel[i, 0]
                                w[ind][1] += self.vel[i, 1]

                            if distr < self.R2:
                                #Hertzian repulsion
                                c = self.epsilon*(1-dist/2.0)**(2) / dist
                                fx, fy = c*x, c*y
                                f[i][0] += fx
                                f[i][1] += fy
                                f[ind][0] -= fx
                                f[ind][1] -= fy

        for i in range(self.N):
            wlen = np.sqrt(w[i][0] * w[i][0] + w[i][1] * w[i][1])
            if self.typ[i] == 1 and wlen != 0:
                f[i][0] += self.flock * w[i][0]/wlen
                f[i][1] += self.flock * w[i][1]/wlen
        
        return f

    def boundary_condition(self):

        for i in range(2):
            mask = (self.pos[:,i] < 0)
            self.pos[mask,i] = self.pos[mask,i] % self.box_side
            #self.vel[mask,i] *= -1 # Un-comment these for hard wall boundary conditions 
    
            mask = (self.pos[:,i] > self.box[i])
            #self.pos[mask,i] = 2*self.box[i]-self.pos[mask,i]
            #self.vel[mask,i] *= -1
            self.pos[mask, i] = self.pos[mask, i] % self.box_side


    def integrate(self, forces):
        """
        Integrate the equations of motion. We are using NSV algorithm

            v_{n+1} = v_n + f*dt
            x_{n+1} = x_n + v_{n+1}*dt

        Parameters:
        -----------
        forces : ndarray[N,2]
            the forces on each particle
        """
        self.vel += forces*self.dt
        self.pos += self.vel*self.dt
    
    def step(self, steps, display_interval, disp):
        """
        Perform a set of integration / BC steps and update plot

        Parameters:
        -----------
        steps : int
            number of time steps of size self.dt to perform

        display_interval : int
            number time steps between display updates.

        disp : `display.Display' object
            the particular display to update 
        """
        for step in range(steps):
            print(str(np.round(step/(steps) * 100, 2)) + "%")
            self.forces = self.force_neighbour() + self.force_prop() + self.force_noise()
            self.integrate(self.forces)
            self.boundary_condition()
            self.tick()

            if step % display_interval == 0 and disp is not None:
                disp.update(self)

 