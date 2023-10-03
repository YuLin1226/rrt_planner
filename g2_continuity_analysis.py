#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import math
import copy
import numpy as np
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import RandomPolynomial, Polynomial
import matplotlib.pyplot as plt
import csv
from numpy import seterr


class ContinuityAnalysis:

    def __init__(self) -> None:
        self.gbm_ = GeneralBicycleModel(0.5, 0, -0.5, 0)

    def retriveTrajectoryFromCSV(self, file_name):
        node_lists = []
        with open(file_name, newline='') as csvfile:
            rows = csv.reader(csvfile)
            skip_first = True
            for row in rows:
                if skip_first:
                    skip_first = False
                    continue
                node = []
                for i, element in enumerate(row):    
                    if i == 4:
                        # node[4] is mode type, which is a string.
                        node.append(element)
                    else:
                        node.append(float(element))
                node_lists.append(node)
        return node_lists

    def computeNextNodePose(self, last_x:float, last_y:float, last_yaw:float, front_wheel_travel_poly:Polynomial, rear_wheel_travel_poly:Polynomial, front_wheel_steer_poly:Polynomial, rear_wheel_steer_poly:Polynomial, t:float, dt:float):
        
        def computeVelocity(vf, theta_f, vr, theta_r, L=1):
            vx = (vf * math.cos(theta_f) + vr * math.cos(theta_r)) / 2
            vy = (vf * math.sin(theta_f) + vr * math.sin(theta_r)) / 2
            w  = (vf * math.sin(theta_f) - vr * math.sin(theta_r)) / L
            return vx, vy, w

        front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
        front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
        rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
        rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_

        dfront_speed = front_wheel_travel_poly.a_ * t *2 + front_wheel_travel_poly.b_
        dfront_steer = front_wheel_steer_poly.a_ * t *2 + front_wheel_steer_poly.b_
        drear_speed = rear_wheel_travel_poly.a_ * t *2 + rear_wheel_travel_poly.b_
        drear_steer = rear_wheel_steer_poly.a_ * t *2 + rear_wheel_steer_poly.b_

        vx, vy, w = computeVelocity(
            vf=front_speed,
            theta_f=front_steer,
            vr=rear_speed,
            theta_r=rear_steer
        )
        x = last_x + (vx * math.cos(last_yaw) - vy * math.sin(last_yaw)) * dt
        y = last_y + (vx * math.sin(last_yaw) + vy * math.cos(last_yaw)) * dt
        yaw = last_yaw + w * dt
        return x, y, yaw, front_speed, front_steer, rear_speed, rear_steer, dfront_speed, dfront_steer, drear_speed, drear_steer

    def interpolateNodesToGetFullTrajectory(self, node_lists, num_interval=100):
        pts_x, pts_y, pts_yaw, pts_mode = [], [], [], []
        pts_vf, pts_vr, pts_sf, pts_sr = [], [], [], []
        pts_dvf, pts_dvr, pts_dsf, pts_dsr = [], [], [], []
        # each element in node_lists has 2 polynomial sets.
        for i, node in enumerate(node_lists):
            if i == 0:
                # pts_x.append(node[0])
                # pts_y.append(node[1])
                # pts_yaw.append(node[2])
                # pts_mode.append(node[4])
                continue
            front_wheel_travel_poly_1 = Polynomial(node[5], node[6], node[7])
            front_wheel_travel_poly_2 = Polynomial(node[8], node[9], node[10])
            front_wheel_steer_poly_1 = Polynomial(node[11], node[12], node[13])
            front_wheel_steer_poly_2 = Polynomial(node[14], node[15], node[16])
            rear_wheel_travel_poly_1 = Polynomial(node[17], node[18], node[19])
            rear_wheel_travel_poly_2 = Polynomial(node[20], node[21], node[22])
            rear_wheel_steer_poly_1 = Polynomial(node[23], node[24], node[25])
            rear_wheel_steer_poly_2 = Polynomial(node[26], node[27], node[28])
            T = node[3] - node_lists[i-1][3]
            half_T = T / 2
            ts = np.linspace(0, half_T, num_interval) 
            dt = np.average(np.diff(ts))
            x, y, yaw = node_lists[i-1][0], node_lists[i-1][1], node_lists[i-1][2]
            for t in ts:
                x, y, yaw, vf, sf, vr, sr, dvf, dsf, dvr, dsr = self.computeNextNodePose(x, y, yaw, front_wheel_travel_poly_1, rear_wheel_travel_poly_1, front_wheel_steer_poly_1, rear_wheel_steer_poly_1, t, dt)
                pts_x.append(x)
                pts_y.append(y)
                pts_yaw.append(yaw)
                pts_mode.append(node[4])
                pts_vf.append(vf)
                pts_sf.append(sf)
                pts_vr.append(vr)
                pts_sr.append(sr)
                pts_dvf.append(dvf)
                pts_dsf.append(dsf)
                pts_dvr.append(dvr)
                pts_dsr.append(dsr)
            for t in ts:
                x, y, yaw, vf, sf, vr, sr, dvf, dsf, dvr, dsr = self.computeNextNodePose(x, y, yaw, front_wheel_travel_poly_2, rear_wheel_travel_poly_2, front_wheel_steer_poly_2, rear_wheel_steer_poly_2, t, dt)
                pts_x.append(x)
                pts_y.append(y)
                pts_yaw.append(yaw)
                pts_mode.append(node[4])
                pts_vf.append(vf)
                pts_sf.append(sf)
                pts_vr.append(vr)
                pts_sr.append(sr)
                pts_dvf.append(dvf)
                pts_dsf.append(dsf)
                pts_dvr.append(dvr)
                pts_dsr.append(dsr)
        return pts_x, pts_y, pts_yaw, pts_mode, pts_vf, pts_sf, pts_vr, pts_sr, pts_dvf, pts_dsf, pts_dvr, pts_dsr

    def analyseByKinematicEquations(self, node_lists):
        
        def computeVelocity(vf, theta_f, vr, theta_r, L=1):
            vx = (vf * math.cos(theta_f) + vr * math.cos(theta_r)) / 2
            vy = (vf * math.sin(theta_f) + vr * math.sin(theta_r)) / 2
            w  = (vf * math.sin(theta_f) - vr * math.sin(theta_r)) / L
            return vx, vy, w

        def computeVelocityDerivative(vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r, L=1):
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
            try:
                return abs(ddx * dy - dx * ddy) / ((dx**2 + dy**2)**(3/2))
            except:
                print("dx: ",dx)
                print("dy: ",dy)
                print("ddx: ",ddx)
                print("ddy: ",ddy)

        # 1. Get Full Traj (After Interpolation)
        cx, cy, cyaw, cmode, cvf, ctheta_f, cvr, ctheta_r, cdvf, cdtheta_f, cdvr, cdtheta_r = self.interpolateNodesToGetFullTrajectory(node_lists)
        # 2. Use equations to calculate curvature.
        curvature = []
        for x, y, yaw, vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r, i in zip(cx, cy, cyaw, cvf, ctheta_f, cvr, ctheta_r, cdvf, cdtheta_f, cdvr, cdtheta_r, range(len(cx))):
            if i == 0:
                continue
            vx, vy, w = computeVelocity(vf, theta_f, vr, theta_r)
            dvx, dvy, dw = computeVelocityDerivative(vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r)
            dx, dy, dtheta = compute1stStateDerivative(vx, vy, w, yaw)
            ddx, ddy, ddtheta = compute2ndStateDerivative(vx, vy, dvx, dvy, dw, dtheta, yaw)
            k = computeCurvature(dx, dy, ddx, ddy)
            curvature.append(k)
        return curvature
        
if __name__ == '__main__':

    seterr(all='raise')

    CA = ContinuityAnalysis()
    node_lists = CA.retriveTrajectoryFromCSV('output.csv')
    curvature = CA.analyseByKinematicEquations(node_lists)
    
    plt.plot(range(len(curvature)), curvature, 'k-')
    plt.ylabel("Curvature")
    plt.xlabel("Time (Unit: 0.01s)")
    plt.show()


    