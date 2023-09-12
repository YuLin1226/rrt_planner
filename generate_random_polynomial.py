#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import random
import math

class Polynomial:
    def __init__(self, a, b, c) -> None:
        self.a_ = a
        self.b_ = b
        self.c_ = c

class RandomPolynomial:

    def computeAn(self, f0, df0, f_max=0.5, f_min=-0.5, df_max=0.1, df_min=-0.1, half_T=2.5):
        if df0 == 0:
            ub = (f_max - f0) / half_T
            if ub > df_max:
                ub = df_max
            lb = (f_min - f0) / half_T
            if lb < df_min:
                lb = df_min
            dfT = random.uniform(lb, ub)
        else:
            dfT = 0
        an = (dfT - df0) / (2 * half_T)
        return an
    
    def computeBn(self, last_an, last_bn, half_T=2.5):
        return last_bn + 2*half_T*last_an
    
    def computeCn(self, last_an, last_bn, last_cn, half_T=2.5):
        return last_cn + last_an*half_T**2 + last_bn*half_T
    
    def getNewPolynomial(self, last_an, last_bn, last_cn, f_max, f_min, df_max, df_min, half_T):

        new_cn = self.computeCn(last_an=last_an, last_bn=last_bn, last_cn=last_cn, half_T=half_T)
        new_bn = self.computeBn(last_an=last_an, last_bn=last_bn, half_T=half_T)
        new_an = self.computeAn(f0=new_cn, df0=new_bn, f_max=f_max, f_min=f_min, df_max=df_max, df_min=df_min, half_T=half_T)
        return new_an, new_bn, new_cn
    
def printFunction(an, bn, cn):
    print("%f t**2 + %f t + %f"%(an, bn, cn))

def plotFun(an, bn, cn, T=2.5):
    fig, ax = plt.subplots(2, 1)
    t = np.linspace(0, T, 100) 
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

def main1():
    
    RP = RandomPolynomial()
    AN, BN, CN = [], [], []
    N = 100


    for i in range(N):
        print("--- No. %i loop ---"%(i+1))
        if i == 0:
            a, b, c = RP.getNewPolynomial(
                last_an=0,
                last_bn=0,
                last_cn=0,
                f_max=0.5,
                f_min=-0.5,
                df_max=0.1,
                df_min=-0.1,
                T=2.5
            )
        else:
            a, b, c = RP.getNewPolynomial(
                last_an=last_a,
                last_bn=last_b,
                last_cn=last_c,
                f_max=0.5,
                f_min=-0.5,
                df_max=0.1,
                df_min=-0.1,
                T=2.5
            )
        printFunction(a, b, c)
        AN.append(a)
        BN.append(b)
        CN.append(c)
        last_a, last_b, last_c = a, b, c

    plotFun(AN, BN, CN, 2.5)
    plt.show()

def main2():

    RP = RandomPolynomial()
    VAN, VBN, VCN = [], [], []
    for i in range(4):
        if i == 0:
            a, b, c = RP.getNewPolynomial(
                last_an=0,
                last_bn=0,
                last_cn=0,
                f_max=0.47,
                f_min=0.0,
                df_max=0.15,
                df_min=-0.15,
                T=2.5
            )
        else:
            a, b, c = RP.getNewPolynomial(
                last_an=last_a,
                last_bn=last_b,
                last_cn=last_c,
                f_max=0.47,
                f_min=0.0,
                df_max=0.15,
                df_min=-0.15,
                T=2.5
            )
        VAN.append(a)
        VBN.append(b)
        VCN.append(c)
        last_a, last_b, last_c = a, b, c

    SAN, SBN, SCN = [], [], []
    for i in range(4):
        if i == 0:
            a, b, c = RP.getNewPolynomial(
                last_an=0,
                last_bn=0,
                last_cn=0,
                f_max=np.deg2rad(90),
                f_min=np.deg2rad(-90),
                df_max=np.deg2rad(30),
                df_min=np.deg2rad(-30),
                T=2.5
            )
        else:
            a, b, c = RP.getNewPolynomial(
                last_an=last_a,
                last_bn=last_b,
                last_cn=last_c,
                f_max=np.deg2rad(90),
                f_min=np.deg2rad(-90),
                df_max=np.deg2rad(30),
                df_min=np.deg2rad(-30),
                T=2.5
            )
        SAN.append(a)
        SBN.append(b)
        SCN.append(c)
        last_a, last_b, last_c = a, b, c

    fig, ax = plt.subplots(3, 1)
    T = np.linspace(0, 2.5, 100) 
    for va, vb, vc, sa, sb, sc, i in zip(VAN, VBN, VCN, SAN, SBN, SCN, range(len(SCN))):
        VX, VY, W = [],[],[]
        for t in T:
            v = va * t**2 + vb * t + vc
            s = sa * t**2 + sb * t + sc
            vx = 0.5 * (v * math.cos(s) + v*math.cos(s))
            vy = 0.5 * (v * math.sin(s) + v*math.sin(s))
            w = 0.5 * (v * math.sin(s) - v*math.sin(s)) / 1
            VX.append(vx)
            VY.append(vy)
            W.append(w)
        offset = i*2.5
        ax[0].plot(T+offset, VX, color='b')
        ax[1].plot(T+offset, VY, color='b')
        ax[2].plot(T+offset, W, color='b')
    ax[0].set_xlabel('t')
    ax[0].set_ylabel('VX')
    ax[0].grid(True)
    ax[1].set_xlabel('t')
    ax[1].set_ylabel('VY')
    ax[1].grid(True)
    ax[2].set_xlabel('t')
    ax[2].set_ylabel('W')
    ax[2].grid(True)
    plt.show()


if __name__ == '__main__':

    main2()
