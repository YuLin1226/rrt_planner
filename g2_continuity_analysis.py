#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import math
import copy
import numpy as np
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import RandomPolynomial, Polynomial
from csv_writer import Writer
from viz import Visualization


class ContinuityAnalysis:

    def __init__(self) -> None:
        pass

    def analyseByKinematicEquations(self, nodes):
        
        def computeVelocity(vf, theta_f, vr, theta_r, L):
            vx = (vf * math.cos(theta_f) + vr * math.cos(theta_r)) / 2
            vy = (vf * math.sin(theta_f) + vr * math.sin(theta_r)) / 2
            w  = (vf * math.sin(theta_f) - vr * math.sin(theta_r)) / L
            return vx, vy, w

        def computeVelocityDerivative(vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r, L):
            dvx = (dvf * math.cos(theta_f) - vf * dtheta_f * math.sin(theta_f) + dvr * math.cos(theta_r) - vr * dtheta_r * math.sin(theta_r)) / 2
            dvy = (dvf * math.sin(theta_f) + vf * dtheta_f * math.cos(theta_f) + dvr * math.sin(theta_r) + vr * dtheta_r * math.cos(theta_r)) / 2
            dw  = (dvf * math.sin(theta_f) + vf * dtheta_f * math.cos(theta_f) - dvr * math.sin(theta_r) - vr * dtheta_r * math.cos(theta_r)) / L
            return dvx, dvy, dw

        def compute1stStateDerivative(vx, vy, w, theta):
            dx = vx * math.cos(theta) - vy * math.sin(theta)
            dy = vx * math.sin(theta) + vy * math.cos(theta)
            dtheta = w
            return dx, dy, dtheta
        
        def compute2ndStateDerivative(vx, vy, dvx, dvy, dw, dtheta, theta):
            ddx = dvx * math.cos(theta) - vx * dtheta * math.sin(theta) - dvy * math.sin(theta) - vy * dtheta * math.cos(theta)
            ddy = dvx * math.sin(theta) + vx * dtheta * math.cos(theta) + dvy * math.cos(theta) - vy * dtheta * math.sin(theta)
            ddtheta = dw
            return ddx, ddy, ddtheta

        def computeCurvature(dx, dy, ddx, ddy):
            return abs(ddx * dy - dx * ddy) / ((dx**2 + dy**2)**(3/2))

        # 1. Get Full Traj (After Interpolation)
        # 2. Use equations to calculate curvature.

        pass

    