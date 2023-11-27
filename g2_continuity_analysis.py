#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
import csv
from numpy import seterr

class Polynomial:
    def __init__(self, a, b, c) -> None:
        self.a_ = a
        self.b_ = b
        self.c_ = c

class Node:

    def __init__(self, time_stamp, x, y, yaw, vf, vr, theta_f, theta_r, dvf, dvr, dtheta_f, dtheta_r) -> None:
        self.time_stamp_ = time_stamp
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.vf_ = vf
        self.vr_ = vr
        self.theta_f_ = theta_f
        self.theta_r_ = theta_r
        self.dvf_ = dvf
        self.dvr_ = dvr
        self.dtheta_f_ = dtheta_f
        self.dtheta_r_ = dtheta_r

def retrieveNodesFromCSV(file_name:str):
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

def interpolateNodesToGetFullTrajectory(nodes_from_csv, num_interval=10, wheel_base=1) -> list[Node]:
        
    def computeNextNodePose(last_x:float, last_y:float, last_yaw:float, front_wheel_travel_poly:Polynomial, rear_wheel_travel_poly:Polynomial, front_wheel_steer_poly:Polynomial, rear_wheel_steer_poly:Polynomial, t:float, dt:float, wheel_base:float):
        
        def computeVelocity(vf, theta_f, vr, theta_r, wheel_base):
            vx = (vf * math.cos(theta_f) + vr * math.cos(theta_r)) / 2
            vy = (vf * math.sin(theta_f) + vr * math.sin(theta_r)) / 2
            w  = (vf * math.sin(theta_f) - vr * math.sin(theta_r)) / wheel_base
            return vx, vy, w

        vf          = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
        theta_f     = front_wheel_steer_poly.a_  * t**2 + front_wheel_steer_poly.b_  * t + front_wheel_steer_poly.c_
        vr          = rear_wheel_travel_poly.a_  * t**2 + rear_wheel_travel_poly.b_  * t + rear_wheel_travel_poly.c_
        theta_r     = rear_wheel_steer_poly.a_   * t**2 + rear_wheel_steer_poly.b_   * t + rear_wheel_steer_poly.c_

        dvf         = 2 * front_wheel_travel_poly.a_ * t + front_wheel_travel_poly.b_
        dtheta_f    = 2 * front_wheel_steer_poly.a_  * t + front_wheel_steer_poly.b_
        dvr         = 2 * rear_wheel_travel_poly.a_  * t + rear_wheel_travel_poly.b_
        dtheta_r    = 2 * rear_wheel_steer_poly.a_   * t + rear_wheel_steer_poly.b_

        vx, vy, w = computeVelocity(vf=vf, theta_f=theta_f, vr=vr, theta_r=theta_r, wheel_base=wheel_base)
        x = last_x + (vx * math.cos(last_yaw) - vy * math.sin(last_yaw)) * dt
        y = last_y + (vx * math.sin(last_yaw) + vy * math.cos(last_yaw)) * dt
        yaw = last_yaw + w * dt

        return x, y, yaw, vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r

    full_trajectory = []
    for i, node_from_csv in enumerate(nodes_from_csv):
        if i == 0:
            continue
        front_wheel_travel_poly_1 = Polynomial(node_from_csv[5], node_from_csv[6], node_from_csv[7])
        front_wheel_travel_poly_2 = Polynomial(node_from_csv[8], node_from_csv[9], node_from_csv[10])
        front_wheel_steer_poly_1 = Polynomial(node_from_csv[11], node_from_csv[12], node_from_csv[13])
        front_wheel_steer_poly_2 = Polynomial(node_from_csv[14], node_from_csv[15], node_from_csv[16])
        rear_wheel_travel_poly_1 = Polynomial(node_from_csv[17], node_from_csv[18], node_from_csv[19])
        rear_wheel_travel_poly_2 = Polynomial(node_from_csv[20], node_from_csv[21], node_from_csv[22])
        rear_wheel_steer_poly_1 = Polynomial(node_from_csv[23], node_from_csv[24], node_from_csv[25])
        rear_wheel_steer_poly_2 = Polynomial(node_from_csv[26], node_from_csv[27], node_from_csv[28])
        last_node_from_csv = nodes_from_csv[i-1]
        time_start = last_node_from_csv[3]
        time_end = node_from_csv[3]
        T = time_end - time_start
        half_T = T / 2
        ts = np.linspace(0, half_T, num_interval) 
        dt = np.average(np.diff(ts))
        x, y, yaw = last_node_from_csv[0], last_node_from_csv[1], last_node_from_csv[2]
        for t in ts:
            x, y, yaw, vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r = computeNextNodePose(
                last_x=x, 
                last_y=y, 
                last_yaw=yaw, 
                front_wheel_travel_poly=front_wheel_travel_poly_1, 
                rear_wheel_travel_poly=rear_wheel_travel_poly_1, 
                front_wheel_steer_poly=front_wheel_steer_poly_1, 
                rear_wheel_steer_poly=rear_wheel_steer_poly_1, 
                t=t, 
                dt=dt,
                wheel_base=wheel_base)
            node = Node(time_stamp=time_start + t, x=x, y=y, yaw=yaw, vf=vf, vr=vr, theta_f=theta_f, theta_r=theta_r, dvf=dvf, dvr=dvr, dtheta_f=dtheta_f, dtheta_r=dtheta_r)
            full_trajectory.append(node)
        for t in ts:
            x, y, yaw, vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r = computeNextNodePose(
                last_x=x, 
                last_y=y, 
                last_yaw=yaw, 
                front_wheel_travel_poly=front_wheel_travel_poly_2, 
                rear_wheel_travel_poly=rear_wheel_travel_poly_2, 
                front_wheel_steer_poly=front_wheel_steer_poly_2, 
                rear_wheel_steer_poly=rear_wheel_steer_poly_2, 
                t=t, 
                dt=dt,
                wheel_base=wheel_base)
            node = Node(time_stamp=time_start + t + half_T, x=x, y=y, yaw=yaw, vf=vf, vr=vr, theta_f=theta_f, theta_r=theta_r, dvf=dvf, dvr=dvr, dtheta_f=dtheta_f, dtheta_r=dtheta_r)
            full_trajectory.append(node)       
    return full_trajectory

def computeCurvatureOfNode(node:Node, wheel_base=1):
    
    def computeVelocity(vf, theta_f, vr, theta_r, wheel_base=1):
        vx = (vf * math.cos(theta_f) + vr * math.cos(theta_r)) / 2
        vy = (vf * math.sin(theta_f) + vr * math.sin(theta_r)) / 2
        w  = (vf * math.sin(theta_f) - vr * math.sin(theta_r)) / wheel_base
        return vx, vy, w

    def computeDerivativeOfVelocity(vf, theta_f, vr, theta_r, dvf, dtheta_f, dvr, dtheta_r, wheel_base=1):
        dvx = (dvf * math.cos(theta_f) - vf * dtheta_f * math.sin(theta_f) + dvr * math.cos(theta_r) - vr * dtheta_r * math.sin(theta_r)) / 2
        dvy = (dvf * math.sin(theta_f) + vf * dtheta_f * math.cos(theta_f) + dvr * math.sin(theta_r) + vr * dtheta_r * math.cos(theta_r)) / 2
        dw  = (dvf * math.sin(theta_f) + vf * dtheta_f * math.cos(theta_f) - dvr * math.sin(theta_r) - vr * dtheta_r * math.cos(theta_r)) / wheel_base
        return dvx, dvy, dw

    def compute1stDerivativeOfState(vx, vy, w, theta):
        dx = vx * math.cos(theta) - vy * math.sin(theta)
        dy = vx * math.sin(theta) + vy * math.cos(theta)
        dtheta = w
        return dx, dy, dtheta
    
    def compute2ndDerivativeOfState(vx, vy, w, dvx, dvy, dw, theta):
        ddx = dvx * math.cos(theta) - vx * w * math.sin(theta) - dvy * math.sin(theta) - vy * w * math.cos(theta)
        ddy = dvx * math.sin(theta) + vx * w * math.cos(theta) + dvy * math.cos(theta) - vy * w * math.sin(theta)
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

    vf = node.vf_
    vr = node.vr_
    theta_f = node.theta_f_
    theta_r = node.theta_r_
    dvf = node.dvf_
    dvr = node.dvr_
    dtheta_f = node.dtheta_f_
    dtheta_r = node.dtheta_r_
    yaw = node.yaw_

    vx, vy, w = computeVelocity(vf=vf, theta_f=theta_f, vr=vr, theta_r=theta_r, wheel_base=wheel_base)
    dvx, dvy, dw = computeDerivativeOfVelocity(vf=vf, theta_f=theta_f, vr=vr, theta_r=theta_r, dvf=dvf, dtheta_f=dtheta_f, dvr=dvr, dtheta_r=dtheta_r, wheel_base=wheel_base)
    dx, dy, dtheta = compute1stDerivativeOfState(vx=vx, vy=vy, w=w, theta=yaw)
    ddx, ddy, ddtheta = compute2ndDerivativeOfState(vx=vx, vy=vy, w=w, dvx=dvx, dvy=dvy, dw=dw, theta=yaw)
    k = computeCurvature(dx, dy, ddx, ddy)
    return k
        
if __name__ == '__main__':

    seterr(all='raise')
    num_interval=300
    nodes_from_csv = retrieveNodesFromCSV(file_name="output.csv")
    full_trajectory_nodes = interpolateNodesToGetFullTrajectory(nodes_from_csv=nodes_from_csv, num_interval=num_interval)
    time_list = list()
    curvature_list = list()
    for node in full_trajectory_nodes:
        t = node.time_stamp_
        k = computeCurvatureOfNode(node=node)
        if k is None:
            continue
        time_list.append(t)
        curvature_list.append(k)
    plt.plot(time_list, curvature_list, 'k-')
    plt.plot(time_list, curvature_list, 'k.')
    plt.xlabel("Time(s)")
    plt.ylabel("Curvature")
    plt.show()

    


    