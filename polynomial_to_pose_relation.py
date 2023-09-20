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

# 需要一個設計速度、轉向命令的函數。

# 需要一個把命令轉換成姿態的函數：用computeNextNodePose函數即可

# 需要一個可視化姿態移動的函數：用Visualization的plotPath函數即可。

class VehicleModel:

    def __init__(self) -> None:
        self.rp_ = RandomPolynomial()
        self.linear_v_max_ = 0.5
        self.linear_v_min_ = 0
        self.linear_a_max_ = 0.1
        self.linear_a_min_ = -0.1
        self.angle_max_ = np.deg2rad(90)
        self.angle_min_ = np.deg2rad(-90)
        self.angular_v_max_ = np.deg2rad(30)
        self.angular_v_min_ = np.deg2rad(-30)
        self.T_ = 5
        self.wheel_base_ = 1
    
    def makeNode(self, last_x:float, last_y:float, last_yaw:float, mode:str):

        front_wheel_info, rear_wheel_info = self.makeWheelInfos(mode)
        x, y, yaw = self.computeNextNodePose(last_x, last_y, last_yaw, front_wheel_info, rear_wheel_info, self.T_)
        return GeneralizedBicycleModelNode(
            front_wheel=front_wheel_info, 
            rear_wheel=rear_wheel_info, 
            time_stamp=self.T_,
            x=x, 
            y=y, 
            yaw=yaw, 
            motion_mode=mode, 
            parent_idx=0)

    def computeNextNodePose(self, last_x:float, last_y:float, last_yaw:float, front_wheel:wheelInfo, rear_wheel:wheelInfo, T:float, num_interval=1000):
        "A node has 2 polynomial sets."
        x, y, yaw = last_x, last_y, last_yaw
        half_T = T / 2
        ts = np.linspace(0, half_T, num_interval) 
        dt = np.average(np.diff(ts))
        for i in range(2):
            for t in ts:
                front_wheel_travel_poly = front_wheel.travel_polynomials_[i]
                front_wheel_steer_poly = front_wheel.steer_polynomials_[i]
                rear_wheel_travel_poly = rear_wheel.travel_polynomials_[i]
                rear_wheel_steer_poly = rear_wheel.steer_polynomials_[i]
                front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
                front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
                rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
                rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_
                vx = 0.5 * (front_speed * math.cos(front_steer) + rear_speed*math.cos(rear_steer))
                vy = 0.5 * (front_speed * math.sin(front_steer) + rear_speed*math.sin(rear_steer))
                w = 0.5 * (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
                x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
                y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
                yaw = yaw + w * dt
        return x, y, yaw
    
    def makePolynomials(self, a0, b0, c0, f_max, f_min, df_max, df_min, T):

        half_T = T / 2
        a1, b1, c1 = self.rp_.getNewPolynomial(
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
        a2, b2, c2 = self.rp_.getNewPolynomial(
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

    def negativePolynomials(self, polynomials):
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

    def makeSpeedPolynomial(self):
        return self.makePolynomials(0, 0, 0, self.linear_v_max_, self.linear_v_min_, self.linear_a_max_, self.linear_a_min_, self.T_)

    def makeSteerPolynomial(self, mode):

        def generateDifferentialSteerPolynomial(poly:Polynomial, half_T):
            cn = self.rp_.computeCn(poly.a_, poly.b_, poly.c_, half_T)
            bn = self.rp_.computeBn(poly.a_, poly.b_, half_T)
            an = 0
            return Polynomial(an, bn, cn)
        if mode == "differential":
            diff_steer_poly = generateDifferentialSteerPolynomial(Polynomial(0, 0, self.angle_max_), self.T_ / 2)
            return [diff_steer_poly, diff_steer_poly]
        else:
            return self.makePolynomials(0, 0, 0, self.angle_max_, self.angle_min_, self.angular_v_max_, self.angular_v_min_, self.T_)

    def makeWheelInfos(self, mode:str):

        if mode == "crab":
            speed_polys = self.makeSpeedPolynomial()
            steer_polys = self.makeSteerPolynomial(mode="crab")
            front_wheel_info = wheelInfo(speed_polys, steer_polys)
            rear_wheel_info = wheelInfo(speed_polys, steer_polys)
            return front_wheel_info, rear_wheel_info
        elif mode == "ackermann":
            speed_polys = self.makeSpeedPolynomial()
            steer_polys = self.makeSteerPolynomial(mode="ackermann")
            front_wheel_info = wheelInfo(speed_polys, steer_polys)
            negative_steer_polys = self.negativePolynomials(steer_polys)
            rear_wheel_info = wheelInfo(speed_polys, negative_steer_polys)
            return front_wheel_info, rear_wheel_info
        elif mode == "differential":
            front_speed_polys = self.makeSpeedPolynomial()
            rear_speed_polys = self.makeSpeedPolynomial()
            steer_polys = self.makeSteerPolynomial(mode="differential")
            front_wheel_info = wheelInfo(front_speed_polys, steer_polys)
            rear_wheel_info = wheelInfo(rear_speed_polys, steer_polys)
            return front_wheel_info, rear_wheel_info
        else:
            print("Mode Error.")

# ----------------------------------------------------------

def makeStartNode(mode) -> GeneralizedBicycleModelNode:
    
    if mode == "differential":
        front_wheel_steer_polynomials = [Polynomial(0, 0, np.deg2rad(90)), Polynomial(0, 0, np.deg2rad(90))]
        rear_wheel_steer_polynomials = [Polynomial(0, 0, np.deg2rad(90)), Polynomial(0, 0, np.deg2rad(90))]
    else:
        front_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
        rear_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    front_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    front_wheel_info = wheelInfo(travel_polynomials=front_wheel_travel_polynomials, steer_polynomials=front_wheel_steer_polynomials)
    rear_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    rear_wheel_info = wheelInfo(travel_polynomials=rear_wheel_travel_polynomials, steer_polynomials=rear_wheel_steer_polynomials)
    time_stamp = 0
    x, y, yaw = 0, 0, 0
    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None", parent_idx=None)

def main1():
    num = 10

    # prob = random.random()
    prob = 0.1
    if prob > 0.66:
        mode = "crab"
        init_node = makeStartNode("crab")
    elif prob < 0.33:
        mode = "differential"
        init_node = makeStartNode("differential")
    else:
        mode = "ackermann"
        init_node = makeStartNode("ackermann")

    VM = VehicleModel()
    node_lists = [init_node]
    for i in range(num):
        init_x = init_node.x_
        init_y = init_node.y_
        init_yaw = init_node.yaw_
        node = VM.makeNode(init_x, init_y, init_yaw, mode)
        node_lists.append(node)

    VIZ = Visualization()
    VIZ.plotPath(node_lists)
    VIZ.vizOn()

if __name__ == '__main__' :
    
    main1()



