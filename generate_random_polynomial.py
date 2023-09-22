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
    
    def makePolynomialConvergeToValue(self, value, last_an, last_bn, last_cn, T):
        
        def computeAnForValue(value, f0, df0, half_T=2.5):
            if df0 == 0:
                inc = (value - f0) / 2 
                dfT = inc * 2 / half_T + df0
            else:
                dfT = 0
            an = (dfT - df0) / (2 * half_T)
            return an

        half_T = T / 2
        cn_1 = self.computeCn(last_an=last_an, last_bn=last_bn, last_cn=last_cn, half_T=half_T)
        bn_1 = self.computeBn(last_an=last_an, last_bn=last_bn, half_T=half_T)
        an_1 = computeAnForValue(value, cn_1, bn_1, half_T)

        cn_2 = self.computeCn(last_an=an_1, last_bn=bn_1, last_cn=cn_1, half_T=half_T)
        bn_2 = self.computeBn(last_an=an_1, last_bn=bn_1, half_T=half_T)
        an_2 = computeAnForValue(value, cn_2, bn_2, half_T)
        
        return [Polynomial(an_1, bn_1, cn_1), Polynomial(an_2, bn_2, cn_2)]
    
    def canConvergeToValue(self, polynomial, value, f_max, f_min, df_max, df_min, T):

        half_T = T / 2
        df0 = self.computeBn(polynomial.a_, polynomial.b_, half_T)
        f0 = self.computeCn(polynomial.a_, polynomial.b_, polynomial.c_, half_T)
        if value > f_max or value < f_min:
            return False
        assert df0 == 0, "df/dt(0) should be zero, but now it is %f."%df0
        ub = (df_max - df0) / 2 * half_T * 2 
        lb = (df_min - df0) / 2 * half_T * 2 
        delta = value - f0
        if delta <= ub and delta >= lb:
            return True
        else:
            return False
        
    def computeValueAtSpecifiedTime(self, poly:Polynomial, t):
        return self.computeCn(poly.a_, poly.b_, poly.c_, t)
    
    def computeDerivativeValueAtSpecifiedTime(self, poly:Polynomial, t):
        return self.computeBn(poly.a_, poly.b_, t)
        
    def leftTranslationByT(self, poly:Polynomial, T):
        new_a = poly.a_
        new_b = poly.b_ + 2 * poly.a_ * T
        new_c = poly.c_ + poly.b_ * T + poly.a_ * (T**2)
        return Polynomial(new_a, new_b, new_c)
    
    def reflectWithRespectToXaxis(self, poly:Polynomial):
        new_a = -poly.a_
        new_b = -poly.b_
        new_c = -poly.c_
        return Polynomial(new_a, new_b, new_c)
    
    def reflectWithRespectToYaxis(self, poly:Polynomial):
        new_a = poly.a_
        new_b = -poly.b_
        new_c = poly.c_
        return Polynomial(new_a, new_b, new_c)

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

    N = 10

    RP = RandomPolynomial()
    VAN, VBN, VCN = [], [], []
    for i in range(N):
        if i == 0:
            a, b, c = RP.getNewPolynomial(
                last_an=0,
                last_bn=0,
                last_cn=0,
                f_max=0.0,
                f_min=-0.47,
                df_max=0.15,
                df_min=-0.15,
                T=2.5
            )
        else:
            a, b, c = RP.getNewPolynomial(
                last_an=last_a,
                last_bn=last_b,
                last_cn=last_c,
                f_max=0.0,
                f_min=-0.47,
                df_max=0.15,
                df_min=-0.15,
                T=2.5
            )
        VAN.append(a)
        VBN.append(b)
        VCN.append(c)
        last_a, last_b, last_c = a, b, c

    SAN, SBN, SCN = [], [], []
    for i in range(N):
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
            vx = 0.5 * (v * math.cos(s) + v*math.cos(-s))
            vy = 0.5 * (v * math.sin(s) + v*math.sin(-s))
            w = 0.5 * (v * math.sin(s) - v*math.sin(-s)) / 1
            print("w =", w)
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

def main3():

    RP = RandomPolynomial()
    AN, BN, CN = [], [], []
    T = 5
    half_T = T / 2
    print("--- No. 1 loop ---")
    a, b, c = RP.getNewPolynomial(
        last_an=0,
        last_bn=0,
        last_cn=0,
        f_max=0.5,
        f_min=0,
        df_max=0.1,
        df_min=-0.1,
        half_T=half_T
    )
    AN.append(a)
    BN.append(b)
    CN.append(c)
    print("--- No. 2 loop ---")
    a, b, c = RP.getNewPolynomial(
        last_an=a,
        last_bn=b,
        last_cn=c,
        f_max=0.5,
        f_min=0,
        df_max=0.1,
        df_min=-0.1,
        half_T=half_T
    )
    AN.append(a)
    BN.append(b)
    CN.append(c)
    print("--- No. 3 loop ---")
    canConvergeToValue = RP.canConvergeToValue(
        polynomial=Polynomial(a, b, c),
        value=0.3,
        f_max=0.5,
        f_min=0,
        df_max=0.1,
        df_min=-0.1,
        T=T
    )
    if canConvergeToValue:
        print("Good")
        polys = RP.makePolynomialConvergeToValue(
            value=0.3,
            last_an=a,
            last_bn=b,
            last_cn=c,
            T=T
        )
        AN.append(polys[0].a_)
        BN.append(polys[0].b_)
        CN.append(polys[0].c_)
        AN.append(polys[1].a_)
        BN.append(polys[1].b_)
        CN.append(polys[1].c_)
    
    plotFun(AN, BN, CN, 2.5)
    plt.show()




if __name__ == '__main__':

    main3()
