#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import random

class RandomPolynomial:

    def computeAn(self, f0, df0, f_max=0.5, f_min=-0.5, df_max=0.1, df_min=-0.1, T=2.5):
        if df0 == 0:
            ub = (f_max - f0) / T
            if ub > df_max:
                ub = df_max
            lb = (f_min - f0) / T
            if lb < df_min:
                lb = df_min
            dfT = random.uniform(lb, ub)
        else:
            dfT = 0
        an = (dfT - df0) / (2 * T)
        return an
    
    def computeBn(self, last_an, last_bn, T=2.5):
        return last_bn + 2*T*last_an
    
    def computeCn(self, last_an, last_bn, last_cn, T=2.5):
        return last_cn + last_an*T**2 + last_bn*T
    
    def getNewPolynomial(self, last_an, last_bn, last_cn, f_max, f_min, df_max, df_min, T):

        new_cn = self.computeCn(last_an=last_an, last_bn=last_bn, last_cn=last_cn, T=T)
        new_bn = self.computeBn(last_an=last_an, last_bn=last_bn, T=T)
        new_an = self.computeAn(f0=new_cn, df0=new_bn, f_max=f_max, f_min=f_min, df_max=df_max, df_min=df_min, T=T)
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


if __name__ == '__main__':

    main1()
