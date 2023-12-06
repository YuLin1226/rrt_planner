#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import random
import math
import copy
import numpy as np
from pathlib import Path
import cv2

from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import Polynomial, PolynomialMethods
from csv_writer import Writer
from viz import Visualization
from map_server import MapServer
import matplotlib.pyplot as plt


class AckermannMode:

    def __init__(self) -> None:
        
        self.angle_max_ = np.deg2rad(89.9)
        self.angle_min_ = np.deg2rad(0)

        self.angle_inc_max_ = np.deg2rad(45)
        self.angle_inc_min_ = np.deg2rad(-45)

        self.speed_max_ = 0.3
        self.speed_min_ = 0

        self.speed_inc_max_ = 0.15
        self.speed_inc_min_ = -0.15

        self.T_ = 5
        self.dt_ = 0.01
        self.num_candidate_ = 5

    def makeSpeedPolynomialsCandidates(self, last_speed_polynomials:list[Polynomial])->list[list[Polynomial]]:
    
        speed_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_speed_polynomials[-1].a_,
            b0=last_speed_polynomials[-1].b_,
            c0=last_speed_polynomials[-1].c_,
            f_max=self.speed_max_,
            f_min=self.speed_min_,
            df_max=self.speed_inc_max_,
            df_min=self.speed_inc_min_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )

        return speed_polynomials_candidates

    def makeSteerPolynomialsCandidates(self, last_steer_polynomials:list[Polynomial])->list[list[Polynomial]]:
        
        steer_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_steer_polynomials[-1].a_,
            b0=last_steer_polynomials[-1].b_,
            c0=last_steer_polynomials[-1].c_,
            f_max=self.angle_max_,
            f_min=self.angle_min_,
            df_max=self.angle_inc_max_,
            df_min=self.angle_inc_min_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )
        
        return steer_polynomials_candidates

    def makeInitSteerPolynomials(self)->list[Polynomial]:
        return [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    
    def makeInitSpeedPolynomials(self)->list[Polynomial]:
        return [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    
    def computePassiveSpeedInc(self, front_steer_polynomials:list[Polynomial], rear_steer_polynomials:list[Polynomial], front_speed_polynomials:list[Polynomial], period:float):

        ts = np.linspace(0, period, int(1 / self.dt_ + 1))
        a_rs = list()
        for t in ts:
            theta_f = getSteerAtTime(steer_polynomials=front_steer_polynomials, t=t, period=period)
            theta_r = getSteerAtTime(steer_polynomials=rear_steer_polynomials, t=t, period=period)
            omega_f = getSteerIncAtTime(steer_polynomials=front_steer_polynomials, t=t, period=period)
            omega_r = getSteerIncAtTime(steer_polynomials=rear_steer_polynomials, t=t, period=period)
            v_f = getSpeedAtTime(speed_polynomials=front_speed_polynomials, t=t, period=period)
            a_f = getSpeedIncAtTime(speed_polynomials=front_speed_polynomials, t=t, period=period)
            a_r = math.cos(theta_f)/math.cos(theta_r)*a_f - math.sin(theta_f)/math.cos(theta_r)*v_f*omega_f + math.cos(theta_f)*math.sin(theta_r)/(math.cos(theta_r)**2)*v_f*omega_r
            a_rs.append(a_r)

        ars = np.array(a_rs)
        return ts, ars
    
    def computePassiveSpeed(self, front_steer_polynomials:list[Polynomial], rear_steer_polynomials:list[Polynomial], front_speed_polynomials:list[Polynomial], period:float):

        ts = np.linspace(0, period, int(1 / self.dt_ + 1))
        v_rs = list()
        for t in ts:
            theta_f = getSteerAtTime(steer_polynomials=front_steer_polynomials, t=t, period=period)
            theta_r = getSteerAtTime(steer_polynomials=rear_steer_polynomials, t=t, period=period)
            v_f = getSpeedAtTime(speed_polynomials=front_speed_polynomials, t=t, period=period)
            v_r = v_f * math.cos(theta_f) / math.cos(theta_r)
            v_rs.append(v_r)
        
        vrs = np.array(v_rs)
        return ts, vrs


def getSteerAtTime(steer_polynomials:list[Polynomial], t:float, period:float):

    if t <= period / 2:
        poly = steer_polynomials[0]
        return poly.a_ * (t**2) + poly.b_ * t + poly.c_
    else:
        poly = steer_polynomials[1]
        t = t - period / 2
        return poly.a_ * (t**2) + poly.b_ * t + poly.c_

def getSpeedAtTime(speed_polynomials:list[Polynomial], t:float, period:float):

    if t <= period / 2:
        poly = speed_polynomials[0]
        return poly.a_ * (t**2) + poly.b_ * t + poly.c_
    else:
        poly = speed_polynomials[1]
        t = t - period / 2
        return poly.a_ * (t**2) + poly.b_ * t + poly.c_

def getSteerIncAtTime(steer_polynomials:list[Polynomial], t:float, period:float):

    if t <= period / 2:
        poly = steer_polynomials[0]
        return 2 * poly.a_ * t + poly.b_
    else:
        poly = steer_polynomials[1]
        t = t - period / 2
        return 2 * poly.a_ * t + poly.b_
    
def getSpeedIncAtTime(speed_polynomials:list[Polynomial], t:float, period:float):

    if t < period / 2:
        poly = speed_polynomials[0]
        return 2 * poly.a_ * t + poly.b_
    else:
        poly = speed_polynomials[1]
        t = t - period / 2
        return 2 * poly.a_ * t + poly.b_

def main():

    ack = AckermannMode()
    init_front_steer_polynomial = ack.makeInitSteerPolynomials()
    init_rear_steer_polynomial = ack.makeInitSteerPolynomials()
    init_front_speed_polynomial = ack.makeInitSpeedPolynomials()

    front_speed_polynomials_candidates = ack.makeSpeedPolynomialsCandidates(last_speed_polynomials=init_front_speed_polynomial)
    front_steer_polynomials_candidates = ack.makeSteerPolynomialsCandidates(last_steer_polynomials=init_front_steer_polynomial)
    rear_steer_polynomials_candidates = ack.makeSteerPolynomialsCandidates(last_steer_polynomials=init_rear_steer_polynomial)

    # for front_speed_polynomials in front_speed_polynomials_candidates:
    front_speed_polynomials = front_speed_polynomials_candidates[0]
    front_steer_polynomials = front_steer_polynomials_candidates[2]
    rear_steer_polynomials = rear_steer_polynomials_candidates[1]
    # # for front_steer_polynomials in front_steer_polynomials_candidates:
    # #     for rear_steer_polynomials in rear_steer_polynomials_candidates:

    ts, passive_speed_inc = ack.computePassiveSpeedInc(front_speed_polynomials=front_speed_polynomials, front_steer_polynomials=front_steer_polynomials, rear_steer_polynomials=rear_steer_polynomials, period=ack.T_)
    ts, passive_speed = ack.computePassiveSpeed(front_speed_polynomials=front_speed_polynomials, front_steer_polynomials=front_steer_polynomials, rear_steer_polynomials=rear_steer_polynomials, period=ack.T_)
    rv = plt.plot(ts, passive_speed, 'r-', label="Rear Wheel - Velocity")
    ra = plt.plot(ts, passive_speed_inc, 'r--', label="Rear Wheel - Acceleration")

    ts = np.linspace(0, ack.T_, int(1/ack.dt_ + 1))
    vs = list()
    incs = list()

    for t in ts:
        v = getSpeedAtTime(speed_polynomials=front_speed_polynomials, t=t, period=ack.T_)
        vs.append(v)
        inc = getSpeedIncAtTime(speed_polynomials=front_speed_polynomials, t=t, period=ack.T_)
        incs.append(inc)
    
    fa = plt.plot(ts, vs, 'b-', label="Front Wheel - Velocity")
    fb = plt.plot(ts, incs, 'b--', label="Front Wheel - Acceleration")
    plt.legend()

    plt.figure()
    ts = np.linspace(0, ack.T_, int(1/ack.dt_ + 1))
    theta_fs = list()
    theta_rs = list()
    for t in ts:
        theta_f = getSteerAtTime(steer_polynomials=front_steer_polynomials, t=t, period=ack.T_)
        theta_fs.append(theta_f)
        theta_r = getSteerAtTime(steer_polynomials=rear_steer_polynomials, t=t, period=ack.T_)
        theta_rs.append(theta_r)
    
    plt.plot(ts, theta_fs, 'b-', label='Front Wheel - Steer')
    plt.plot(ts, theta_rs, 'r-', label='Rear Wheel - Steer')

    plt.legend()
    plt.show()


if __name__ == '__main__':

    main()