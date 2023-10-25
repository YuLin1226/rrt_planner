#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import random
import math

class Polynomial:
    def __init__(self, a, b, c) -> None:
        self.a_ = a
        self.b_ = b
        self.c_ = c

class PolynomialMethods:

    @staticmethod
    def computeAn(f0, df0, f_max=0.5, f_min=-0.5, df_max=0.1, df_min=-0.1, half_T=2.5):
        an_ub, an_lb = PolynomialMethods.getAnBoundary(f0=f0, df0=df0, f_max=f_max, f_min=f_min, df_max=df_max, df_min=df_min, half_T=half_T)
        an = random.uniform(an_lb, an_ub)
        return an
    
    @staticmethod
    def getAnBoundary(f0, df0, f_max=0.5, f_min=-0.5, df_max=0.1, df_min=-0.1, half_T=2.5):
        if df0 == 0:
            dfT_ub = (f_max - f0) / half_T
            if dfT_ub > df_max:
                dfT_ub = df_max
            dfT_lb = (f_min - f0) / half_T
            if dfT_lb < df_min:
                dfT_lb = df_min
        else:
            dfT_ub = dfT_lb = 0
        an_ub = (dfT_ub - df0) / (2 * half_T)
        an_lb = (dfT_lb - df0) / (2 * half_T)
        return an_ub, an_lb

    @staticmethod
    def computeBn(last_an, last_bn, half_T=2.5):
        return last_bn + 2*half_T*last_an
    
    @staticmethod
    def computeCn(last_an, last_bn, last_cn, half_T=2.5):
        return last_cn + last_an*half_T**2 + last_bn*half_T
    
    @staticmethod
    def getNewPolynomial(last_an, last_bn, last_cn, f_max, f_min, df_max, df_min, half_T):

        new_cn = PolynomialMethods.computeCn(last_an=last_an, last_bn=last_bn, last_cn=last_cn, half_T=half_T)
        new_bn = PolynomialMethods.computeBn(last_an=last_an, last_bn=last_bn, half_T=half_T)
        new_an = PolynomialMethods.computeAn(f0=new_cn, df0=new_bn, f_max=f_max, f_min=f_min, df_max=df_max, df_min=df_min, half_T=half_T)
        return new_an, new_bn, new_cn
    
    @staticmethod
    def makePolynomialConvergeToValue(value, last_an, last_bn, last_cn, T):
        
        def makeFirstPolynomial(value, last_an, last_bn, last_cn, half_T):
            c = PolynomialMethods.computeCn(last_an=last_an, last_bn=last_bn, last_cn=last_cn, half_T=half_T)
            b = PolynomialMethods.computeBn(last_an=last_an, last_bn=last_bn, half_T=half_T)
            f0 = c
            df0 = b
            assert df0 == 0, "df/dt(0) should be zero, but now it is %f."%df0
            inc = (value - f0) / 2 
            dfT = inc * 2 / half_T + df0
            a = (dfT - df0) / (2 * half_T)
            return Polynomial(a=a, b=b, c=c)
        
        def makeSecondPolynomial(first_polynomial:Polynomial, half_T):
            c = PolynomialMethods.computeCn(last_an=first_polynomial.a_, last_bn=first_polynomial.b_, last_cn=first_polynomial.c_, half_T=half_T)
            b = PolynomialMethods.computeBn(last_an=first_polynomial.a_, last_bn=first_polynomial.b_, half_T=half_T)
            f0 = c
            df0 = b
            dfT = 0
            a = (dfT - df0) / (2 * half_T)
            return Polynomial(a=a, b=b, c=c)

        half_T = T / 2
        poly_1 = makeFirstPolynomial(value=value, last_an=last_an, last_bn=last_bn, last_cn=last_cn, half_T=half_T)
        poly_2 = makeSecondPolynomial(first_polynomial=poly_1, half_T=half_T)
        return [poly_1, poly_2]
    
    @staticmethod
    def canConvergeToValue(polynomial, value, f_max, f_min, df_max, df_min, T):

        half_T = T / 2
        df0 = PolynomialMethods.computeBn(polynomial.a_, polynomial.b_, half_T)
        f0 = PolynomialMethods.computeCn(polynomial.a_, polynomial.b_, polynomial.c_, half_T)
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
        
    @staticmethod
    def computeValueAtSpecifiedTime(poly:Polynomial, t):
        return PolynomialMethods.computeCn(poly.a_, poly.b_, poly.c_, t)
    
    @staticmethod
    def computeDerivativeValueAtSpecifiedTime(poly:Polynomial, t):
        return PolynomialMethods.computeBn(poly.a_, poly.b_, t)
        
    @staticmethod
    def checkTwoPolynomialsValueEquivalenceAtTime(first_poly:Polynomial, second_poly:Polynomial, t, negative_equivalent:bool):
        
        if not negative_equivalent:
            f0_1 = PolynomialMethods.computeValueAtSpecifiedTime(poly=first_poly, t=t)
            f0_2 = PolynomialMethods.computeValueAtSpecifiedTime(poly=second_poly, t=t)
            err = f0_1 - f0_2
            err = ignoreNumericalError(err)
            return err == 0, f0_1, f0_2
        else:
            f0_1 = PolynomialMethods.computeValueAtSpecifiedTime(first_poly, t)
            f0_2 = PolynomialMethods.computeValueAtSpecifiedTime(second_poly, t)
            err = f0_1 + f0_2
            err = ignoreNumericalError(err)
            return err == 0, f0_1, f0_2

    @staticmethod
    def checkTwoPolynomialsDerivativeValueEquivalenceAtTime(first_poly:Polynomial, second_poly:Polynomial, t, negative_equivalent:bool):
        
        if not negative_equivalent:
            df0_1 = PolynomialMethods.computeDerivativeValueAtSpecifiedTime(poly=first_poly, t=t)
            df0_2 = PolynomialMethods.computeDerivativeValueAtSpecifiedTime(poly=second_poly, t=t)
            err = df0_1 - df0_2
            err = ignoreNumericalError(err)
            return err == 0, df0_1, df0_2
        else:
            df0_1 = PolynomialMethods.computeDerivativeValueAtSpecifiedTime(poly=first_poly, t=t)
            df0_2 = PolynomialMethods.computeDerivativeValueAtSpecifiedTime(poly=second_poly, t=t)
            err = df0_1 + df0_2
            err = ignoreNumericalError(err)
            return err == 0, df0_1, df0_2

    @staticmethod
    def makePolynomialCandidates(a0, b0, c0, f_max, f_min, df_max, df_min, T, num_candidate):

        def makeFirstPolynomialCandidates(last_an, last_bn, last_cn, f_max, f_min, df_max, df_min, half_T) -> list[Polynomial]:
            new_c = PolynomialMethods.computeCn(last_an=last_an, last_bn=last_bn, last_cn=last_cn, half_T=half_T)
            new_b = PolynomialMethods.computeBn(last_an=last_an, last_bn=last_bn, half_T=half_T)
            new_a_ub, new_a_lb = PolynomialMethods.getAnBoundary(f0=new_c, df0=new_b, f_max=f_max, f_min=f_min, df_max=df_max, df_min=df_min, half_T=half_T)
            a_candidates = np.linspace(new_a_ub, new_a_lb, num_candidate)
            first_polynomial_candidates = []
            for new_a in a_candidates:
                first_polynomial_candidates.append(Polynomial(a=new_a, b=new_b, c=new_c))
            return first_polynomial_candidates

        def makeSecondPolynomialFromFirstPolynomialCandidates(first_polynomial_candidates:list[Polynomial], half_T) -> list[Polynomial]:

            def makeSecondPolynomial(first_polynomial:Polynomial, half_T):
                c = PolynomialMethods.computeCn(last_an=first_polynomial.a_, last_bn=first_polynomial.b_, last_cn=first_polynomial.c_, half_T=half_T)
                b = PolynomialMethods.computeBn(last_an=first_polynomial.a_, last_bn=first_polynomial.b_, half_T=half_T)
                f0 = c
                df0 = b
                dfT = 0
                a = (dfT - df0) / (2 * half_T)
                return Polynomial(a=a, b=b, c=c)

            corresponding_second_polynomials = []
            for poly_1 in first_polynomial_candidates:
                poly_2 = makeSecondPolynomial(first_polynomial=poly_1, half_T=half_T)
                corresponding_second_polynomials.append(poly_2)
            return corresponding_second_polynomials
        
        def combineTwoPolynomialCandidates(first_polynomial_candidates:list[Polynomial], corresponding_second_polynomials:list[Polynomial]) -> list[list[Polynomial]]:
            combined_polynomial_sets = []
            for poly_1, poly_2 in zip(first_polynomial_candidates, corresponding_second_polynomials):
                combined_polynomial_sets.append([poly_1, poly_2])
            return combined_polynomial_sets

        half_T = T / 2
        first_polynomial_candidates = makeFirstPolynomialCandidates(last_an=a0, last_bn=b0, last_cn=c0, f_max=f_max, f_min=f_min, df_max=df_max, df_min=df_min, half_T=half_T)
        corresponding_second_polynomials = makeSecondPolynomialFromFirstPolynomialCandidates(first_polynomial_candidates=first_polynomial_candidates, half_T=half_T)
        combined_polynomial_sets = combineTwoPolynomialCandidates(first_polynomial_candidates=first_polynomial_candidates, corresponding_second_polynomials=corresponding_second_polynomials)
        return combined_polynomial_sets

    @staticmethod
    def makePolynomials(a0, b0, c0, f_max, f_min, df_max, df_min, T):

        half_T = T / 2
        a1, b1, c1 = PolynomialMethods.getNewPolynomial(
            last_an=a0,
            last_bn=b0,
            last_cn=c0,
            f_max=f_max,
            f_min=f_min,
            df_max=df_max,
            df_min=df_min,
            half_T=half_T
        )
        poly_1 = Polynomial(a1, b1, c1)
        a2, b2, c2 = PolynomialMethods.getNewPolynomial(
            last_an=a1,
            last_bn=b1,
            last_cn=c1,
            f_max=f_max,
            f_min=f_min,
            df_max=df_max,
            df_min=df_min,
            half_T=half_T
        )
        poly_2 = Polynomial(a2, b2, c2)
        return [poly_1, poly_2]

    @staticmethod
    def negativePolynomials(polynomials):
        poly_1 = Polynomial(
            a=-polynomials[0].a_,
            b=-polynomials[0].b_,
            c=-polynomials[0].c_
        )
        poly_2 = Polynomial(
            a=-polynomials[1].a_,
            b=-polynomials[1].b_,
            c=-polynomials[1].c_
        )
        return [poly_1, poly_2]

# -------------------------------- Math Tool ----------------------------------

def ignoreNumericalError(val, err_limit=1e-8):
    if val < err_limit and val > 0:
        return 0
    elif val < 0 and val > err_limit * -1:
        return 0
    else:
        return val