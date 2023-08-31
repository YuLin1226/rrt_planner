#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import numpy as np
from scipy.optimize import minimize
import random

def constraint1(xy, b, c, vmin):
    x, y = xy
    return x * y**2 + b * y + c - vmin

def constraint2(xy, b, c, vmax):
    x, y = xy
    return -x * y**2 - b * y - c + vmax

def constraint3(xy, a, b):
    x, y = xy
    return 2 * x * y + b + a

def constraint4(xy, a, b):
    x, y = xy
    return -2 * x * y - b + a

def constraint5(xy):
    x, y = xy
    return y

def constraint6(xy, T):
    x, y = xy
    return T - y

def feasible_region(a, b, c, T, vmin, vmax):
    constraints = ({'type': 'ineq', 'fun': constraint1, 'args': (b, c, vmin)},
                   {'type': 'ineq', 'fun': constraint2, 'args': (b, c, vmax)},
                   {'type': 'ineq', 'fun': constraint3, 'args': (a, b)},
                   {'type': 'ineq', 'fun': constraint4, 'args': (a, b)},
                   {'type': 'ineq', 'fun': constraint5},
                   {'type': 'ineq', 'fun': constraint6, 'args': (T,)})

    bounds = [(None, None), (0, None)]  # x is unbounded, y >= 0

    init_x = random.uniform(0, 1000)
    init_y = random.uniform(0, T)

    initial_guess = [init_x, init_y]  # Initial guess for x and y

    result = minimize(lambda xy: 0, initial_guess, bounds=bounds, constraints=constraints)

    if result.success:
        return result.x
    else:
        return None

# User inputs
a = 0.3
b = 0
c = 0
T = 5
vmin = 0.0
vmax = 0.5

for i in range(5):
    print("---------------------------------------------------")
    # Call the function to determine feasible solution
    feasible_solution = feasible_region(a, b, c, T, vmin, vmax)

    if feasible_solution is not None:
        x_optimal, y_optimal = feasible_solution
        print("Feasible solution found:")
        print("x =", x_optimal)
        print("y =", y_optimal)
    else:
        print("No feasible solution found.")
