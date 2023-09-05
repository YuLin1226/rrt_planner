#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import random


def feasible_region(an_guess, a, b, c, T, vmin, vmax):
    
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
    
    constraints = ({'type': 'ineq', 'fun': constraint1, 'args': (b, c, vmin)},
                   {'type': 'ineq', 'fun': constraint2, 'args': (b, c, vmax)},
                   {'type': 'ineq', 'fun': constraint3, 'args': (a, b)},
                   {'type': 'ineq', 'fun': constraint4, 'args': (a, b)},
                   {'type': 'ineq', 'fun': constraint5},
                   {'type': 'ineq', 'fun': constraint6, 'args': (T,)})

    bounds = [(None, None), (0, None)]  # x is unbounded, y >= 0

    if an_guess is None:
        init_x = random.uniform(0, 1)
        init_y = random.uniform(0, T)
    else:
        init_x = random.uniform(0, an_guess)
        init_y = random.uniform(0, T)


    initial_guess = [init_x, init_y]  # Initial guess for x and y

    result = minimize(lambda xy: 0, initial_guess, bounds=bounds, constraints=constraints)

    if result.success:
        return result.x
    else:
        return None

def find_f_max(a, b, c, T):

    def objective_function(t, a, b, c):
        x = t
        return -(a*(x**2) + b *x + c)

    def constraint1(t):
        x = t
        return x

    def constraint2(t, T):
        x= t
        return T - x

    constraints = ({'type': 'ineq', 'fun': constraint1},
                   {'type': 'ineq', 'fun': constraint2, 'args': (T,)})
    
    bounds = [(0, None)]  # x is unbounded, y >= 0

    init_x = random.uniform(0, T)

    initial_guess = [init_x]  # Initial guess for x and y

    result = minimize(objective_function, initial_guess, args=(a, b, c), bounds=bounds, constraints=constraints)

    if result.success:
        return -result.fun
    else:
        return None

def find_f_min(a, b, c, T):

    def objective_function(t, a, b, c):
        x = t
        return (a*(x**2) + b *x + c)

    def constraint1(t):
        x = t
        return x

    def constraint2(t, T):
        x= t
        return T - x

    constraints = ({'type': 'ineq', 'fun': constraint1},
                   {'type': 'ineq', 'fun': constraint2, 'args': (T,)})
    
    bounds = [(0, None)]  # x is unbounded, y >= 0

    init_x = random.uniform(0, T)

    initial_guess = [init_x]  # Initial guess for x and y

    result = minimize(objective_function, initial_guess, args=(a, b, c), bounds=bounds, constraints=constraints)

    if result.success:
        return -result.fun
    else:
        return None

def find_df_max(a, b, T):

    def objective_function(t, a, b):
        x = t
        return -(2*a*x + b)

    def constraint1(t):
        x = t
        return x

    def constraint2(t, T):
        x= t
        return T - x

    constraints = ({'type': 'ineq', 'fun': constraint1},
                   {'type': 'ineq', 'fun': constraint2, 'args': (T,)})
    
    bounds = [(0, None)]  # x is unbounded, y >= 0

    init_x = random.uniform(0, T)

    initial_guess = [init_x]  # Initial guess for x and y

    result = minimize(objective_function, initial_guess, args=(a, b), bounds=bounds, constraints=constraints)

    if result.success:
        return -result.fun
    else:
        return None
    
def find_df_min(a, b, T):

    def objective_function(t, a, b):
        x = t
        return (2*a*x + b)

    def constraint1(t):
        x = t
        return x

    def constraint2(t, T):
        x= t
        return T - x

    constraints = ({'type': 'ineq', 'fun': constraint1},
                   {'type': 'ineq', 'fun': constraint2, 'args': (T,)})
    
    bounds = [(0, None)]  # x is unbounded, y >= 0

    init_x = random.uniform(0, T)

    initial_guess = [init_x]  # Initial guess for x and y

    result = minimize(objective_function, initial_guess, args=(a, b), bounds=bounds, constraints=constraints)

    if result.success:
        return -result.fun
    else:
        return None

def updatePolynomial(an_guess, bn, cn, T=5, vmin=0.0, vmax=0.5, acc=0.5):

    flag1 = False
    flag2 = False
    flag3 = False
    flag4 = False

    while (not flag1 or not flag2 or not flag3 or not flag4):
    
        feasible_solution = feasible_region(an_guess, acc, bn, cn, T, vmin, vmax)
        if feasible_solution is not None:
            x_optimal, y_optimal = feasible_solution
        else:
            continue

        max_val_solution = find_f_max(x_optimal, bn, cn, T)
        if max_val_solution is not None:
            max_val = max_val_solution
            if max_val <= vmax:
                flag1 = True
            else:
                continue
        else:
            continue

        min_val_solution = find_f_min(x_optimal, bn, cn, T)
        if min_val_solution is not None:
            min_val = min_val_solution
            if min_val >= vmin:
                flag2 = True
            else:
                continue
        else:
            continue

        max_df_val_solution = find_df_max(x_optimal, bn, T)
        if max_df_val_solution is not None:
            max_df_val = max_df_val_solution
            if max_df_val <= acc:
                flag3 = True
            else:
                continue
        else:
            continue

        min_df_val_solution = find_df_min(x_optimal, bn, T)
        if min_df_val_solution is not None:
            min_df_val = min_df_val_solution
            if min_df_val >= -acc:
                flag4 = True
            else:
                continue
        else:
            continue

    print("max =", max_val)
    print("min =", min_val)
    print("max df =", max_df_val)
    print("min df =", min_df_val)

    return x_optimal

def calculateBn(last_an, last_bn, T=5):
    return last_bn + 2*T*last_an

def calculateCn(last_an, last_bn, last_cn, T=5):
    return last_cn + last_an*T**2 + last_bn*T

def plotFun(an, bn, cn, T=5):

    fig, ax = plt.subplots(2, 1)
    t = np.linspace(0, T, 100)  # You can adjust the number of points (100 in this example)

    for a, b, c, i in zip(an, bn, cn, range(len(an))):

        offset = i*T
        f = a * t**2 + b * t + c
        ax[0].plot(t+offset, f, color='b')
        df = 2 * a * t + b
        ax[1].plot(t+offset, df, color='b')

    ax[0].set_xlabel('t')
    ax[0].set_ylabel('f(t)')
    ax[0].grid(True)
    ax[1].set_xlabel('t')
    ax[1].set_ylabel('df(t)')
    ax[1].grid(True)

def plotTest():
    an0 = 0.002083155494794875
    bn0 = 0
    cn0 = 0
    bn1 = 0.02083155494794875
    cn1 = 0.052078887369871874
    an1 = 0.0020413070892496923
    bn2 = 0.04124462584044567
    cn2 = 0.20726933934085792
    an2 = 0.00028586546978193173
    bn3 = 0.04410328053826499
    cn3 = 0.4206391052876346
    an3 = 0.00013049366893981698
    an = [an0, an1, an2, an3]
    bn = [bn0, bn1, bn2, bn3]
    cn = [cn0, cn1, cn2, cn3]
    plotFun(an, bn, cn)
    plt.show()

def calculateAn(f0, df0, f_max=0.5, T=5):

    def calculateRatio(x, y):
        return abs(x/y)
    def randomSelectDfT(x1, x2):
        return random.uniform(x1, x2)
    
    df_max = f_max / T
    if df0 == 0:
        dfT = randomSelectDfT(0, df_max)
    elif df0 > 0:
        # 折線向下，先看df + a區會不會大於fmax
        # 然後再看df + a + b區會不會小於0
        delta = df0 * T / 2 # delta > 0
        ratio = calculateRatio(f_max - f0, delta)
        print("df0 > 0, ratio = ", ratio)
        if ratio > 1:
            # f_max - f0 > ratio * delta
            dfT = randomSelectDfT(0, -df_max)
        else:
            # a區最大值為 delta * ratio
            # f_max - f0 <= ratio * delta
            dfT = randomSelectDfT(0, df0 * (1 - 1 / ratio))
    else:
        # 折線向上，先看df+a區會不會小於0
        # 然後再看df + a +b區會不會大於fmax
        delta = df0 * T / 2 # delta < 0 
        ratio = calculateRatio(f0, delta)
        print("df0 < 0, ratio = -", ratio)
        if ratio > 1:
            # f0 > ratio * delta
            dfT = randomSelectDfT(0, df_max)
        else:
            # f0 <= ratio * delta
            dfT = randomSelectDfT(0, df0 * (1 - 1 / ratio))
    
    print("dfT =", dfT)
    an = (dfT - df0) / (2 * T)
    return an




def printFunction(an, bn, cn):

    print("%f t**2 + %f t + %f"%(an, bn, cn))

def main1():

    AN, BN, CN = [], [], []
    N = 8
    for i in range(N):
        print("--- No. %i loop ---"%(i+1))
        if i == 0:
            cn0 = 0
            bn0 = 0
            an0 = calculateAn(cn0, bn0)
        else:
            bn1 = calculateBn(an0, bn0, 5)
            cn1 = calculateCn(an0, bn0, cn0)
            an1 = calculateAn(cn1, bn1)
            an0 = an1
            bn0 = bn1
            cn0 = cn1
        printFunction(an0, bn0, cn0)
        AN.append(an0)
        BN.append(bn0)
        CN.append(cn0)

    plotFun(AN, BN, CN)
    plt.show()



if __name__ == '__main__':

    main1()


    # print("--- 1st ---")
    # bn0 = 0
    # cn0 = 0
    # an0 = updatePolynomial(None, bn0, cn0)
    # print("an0 =", an0)

    # print("--- 2nd ---")
    # bn1 = calculateBn(an0, bn0)
    # cn1 = calculateCn(an0, bn0, cn0)
    # an1 = updatePolynomial(an0, bn1, cn1)
    # print("bn1 =", bn1)
    # print("cn1 =", cn1)
    # print("an1 =", an1)

    # print("---3rd ---")
    # bn2 = calculateBn(an1, bn1)
    # cn2 = calculateCn(an1, bn1, cn1)
    # an2 = updatePolynomial(an1, bn2, cn2)
    # print("bn2 =", bn2)
    # print("cn2 =", cn2)
    # print("an2 =", an2)

    # plt.show()