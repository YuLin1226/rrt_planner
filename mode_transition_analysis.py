#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import math
import copy
import numpy as np
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import RandomPolynomial, Polynomial
from area_calculation import AreaCalculation
from viz import Visualization
import matplotlib.pyplot as plt

class Planner:
    def __init__(self) -> None:

        self.node_lists_from_start_ = []
        self.node_lists_from_goal_ = []
        self.tree_connection_dist_ = 5

        self.final_trajectory_ = []

        self.obstacle_lists = []

        self.start_node_ = None
        self.goal_node_ = None
        self.fixed_length_ = 1
        self.wheel_base_ = 1
        self.gbm_ = GeneralBicycleModel(self.wheel_base_ / 2, 0, -self.wheel_base_ / 2, 0)
        self.rp_ = RandomPolynomial()
        self.max_travel_speed_ = 0.5
        self.max_steer_angle_per_loop_ = math.pi / 180 * 20
        self.travel_speed_inc_rate_ = 0.2
        self.steer_angle_inc_rate_ = np.deg2rad(30)
        self.dt_ = 0.2
        self.search_area_ = [[-10,30], [-10,30]]
        self.tolerance_ = 2.5
        self.goal_reached_ = False
        self.iteration_nums_ = 300

        self.wheel_max_travel_speed_ = 0.47
        self.wheel_min_travel_speed_ = 0.0
        self.wheel_max_travel_speed_inc_rate_ = 0.15
        self.wheel_min_travel_speed_inc_rate_ = -0.15
        self.wheel_max_steer_angel_ = np.deg2rad(90)
        self.wheel_min_steer_angel_ = np.deg2rad(-90)
        self.wheel_max_steer_angel_inc_rate_ = np.deg2rad(30)
        self.wheel_min_steer_angel_inc_rate_ = np.deg2rad(-30)
        self.wheel_max_steer_angel_for_ackermann_ = np.deg2rad(45)
        self.wheel_min_steer_angel_for_ackermann_ = np.deg2rad(-45)
        self.T_ = 5

    def makeInitNode(self, vf, sf, vr, sr, mode):

        front_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, vf)]
        front_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, sf)]
        front_wheel_info = wheelInfo(travel_polynomials=front_wheel_travel_polynomials, steer_polynomials=front_wheel_steer_polynomials)
        rear_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, vr)]
        rear_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, sr)]
        rear_wheel_info = wheelInfo(travel_polynomials=rear_wheel_travel_polynomials, steer_polynomials=rear_wheel_steer_polynomials)
        time_stamp = 0
        x, y, yaw = 0, 0, 0
        return GeneralizedBicycleModelNode(
            front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
            x=x, y=y, yaw=yaw, motion_mode=mode, parent_idx=None)

    def analyseCase1(self, v):

        self.start_node_ = self.makeInitNode(v, np.deg2rad(74.99), v, np.deg2rad(74.99), "crab")
        self.node_lists_from_start_.append(self.start_node_)

        last_node = self.start_node_

        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        is_switch_to_ackermann_successful = self.rp_.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=np.deg2rad(0), 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)        
        assert is_switch_to_ackermann_successful, "Case 1 Analysis Error."

        new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=np.deg2rad(0), 
            last_an=steer_poly_2.a_, 
            last_bn=steer_poly_2.b_, 
            last_cn=steer_poly_2.c_, 
            T=self.T_)
        
        new_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=0.47, 
            last_an=travel_poly_2.a_, 
            last_bn=travel_poly_2.b_, 
            last_cn=travel_poly_2.c_, 
            T=self.T_)

        front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)

        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="crab/ackermann", parent_idx=0)

        self.node_lists_from_start_.append(new_node)

        return self.node_lists_from_start_
    
    def analyseCase2(self, v):

        self.start_node_ = self.makeInitNode(v, np.deg2rad(44.99), v, np.deg2rad(-44.99), "ackermann")
        self.node_lists_from_start_.append(self.start_node_)

        last_node = self.start_node_

        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        is_switch_to_crab_successful = self.rp_.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=np.deg2rad(0), 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)        
        assert is_switch_to_crab_successful, "Case 2 Analysis Error."

        new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=np.deg2rad(0), 
            last_an=steer_poly_2.a_, 
            last_bn=steer_poly_2.b_, 
            last_cn=steer_poly_2.c_, 
            T=self.T_)
        
        new_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=0.47, 
            last_an=travel_poly_2.a_, 
            last_bn=travel_poly_2.b_, 
            last_cn=travel_poly_2.c_, 
            T=self.T_)

        front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
        negative_steer_polynomials = self.negativePolynomials(new_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=negative_steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)

        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="ackermann/crab", parent_idx=0)

        self.node_lists_from_start_.append(new_node)

        return self.node_lists_from_start_

    def analyseCase3(self, v):

        self.start_node_ = self.makeInitNode(v, np.deg2rad(15.01), v, np.deg2rad(15.01), "crab")
        self.node_lists_from_start_.append(self.start_node_)

        last_node = self.start_node_

        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        is_switch_to_differential_successful = self.rp_.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=np.deg2rad(90), 
            f_max=self.wheel_max_steer_angel_, 
            f_min=self.wheel_min_steer_angel_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)        
        assert is_switch_to_differential_successful, "Case 3 Analysis Error."

        new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=np.deg2rad(90), 
            last_an=steer_poly_2.a_, 
            last_bn=steer_poly_2.b_, 
            last_cn=steer_poly_2.c_, 
            T=self.T_)
        
        new_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=0.47, 
            last_an=travel_poly_2.a_, 
            last_bn=travel_poly_2.b_, 
            last_cn=travel_poly_2.c_, 
            T=self.T_)

        front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)

        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="crab/differential", parent_idx=0)

        self.node_lists_from_start_.append(new_node)

        return self.node_lists_from_start_
    
    def analyseCase4(self, vf, vr):

        self.start_node_ = self.makeInitNode(vf, np.deg2rad(90), vr, np.deg2rad(90), "differential")
        self.node_lists_from_start_.append(self.start_node_)

        last_node = self.start_node_

        front_travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        rear_travel_poly_2 = last_node.rear_wheel_.travel_polynomials_[-1]

        vf = self.rp_.computeCn(front_travel_poly_2.a_, front_travel_poly_2.b_, front_travel_poly_2.c_, self.T_ / 2)
        vr = self.rp_.computeCn(rear_travel_poly_2.a_, rear_travel_poly_2.b_, rear_travel_poly_2.c_, self.T_ / 2)
        target_v = (vf + vr) / 2

        flag_1 = self.rp_.canConvergeToValue(
            polynomial=front_travel_poly_2, 
            value=target_v, 
            f_max=self.wheel_max_travel_speed_, 
            f_min=self.wheel_min_travel_speed_, 
            df_max=self.wheel_max_travel_speed_inc_rate_, 
            df_min=self.wheel_min_travel_speed_inc_rate_, 
            T=self.T_)
        flag_2 = self.rp_.canConvergeToValue(
            polynomial=front_travel_poly_2, 
            value=target_v, 
            f_max=self.wheel_max_travel_speed_, 
            f_min=self.wheel_min_travel_speed_, 
            df_max=self.wheel_max_travel_speed_inc_rate_, 
            df_min=self.wheel_min_travel_speed_inc_rate_, 
            T=self.T_)

        is_switch_to_crab_successful = flag_1 & flag_2
        assert is_switch_to_crab_successful, "Case 4 Analysis Error."

        new_front_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=target_v, 
            last_an=front_travel_poly_2.a_, 
            last_bn=front_travel_poly_2.b_, 
            last_cn=front_travel_poly_2.c_, 
            T=self.T_)
        new_rear_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=target_v, 
            last_an=rear_travel_poly_2.a_, 
            last_bn=rear_travel_poly_2.b_, 
            last_cn=rear_travel_poly_2.c_, 
            T=self.T_)
        differential_steer_polynomials = [Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_), Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_)]
        front_wheel = wheelInfo(travel_polynomials=new_front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=new_rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="differential/crab", parent_idx=0)
        
        self.node_lists_from_start_.append(new_node)
        return self.node_lists_from_start_

    def analyseCase5(self, theta_in_deg):

        self.start_node_ = self.makeInitNode(self.max_travel_speed_, np.deg2rad(theta_in_deg), self.max_travel_speed_, np.deg2rad(-theta_in_deg), "ackermann")
        self.node_lists_from_start_.append(self.start_node_)

        last_node = self.start_node_

        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]

        new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=np.deg2rad(theta_in_deg), 
            last_an=steer_poly_2.a_, 
            last_bn=steer_poly_2.b_, 
            last_cn=steer_poly_2.c_, 
            T=self.T_)
        
        new_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=0.47, 
            last_an=travel_poly_2.a_, 
            last_bn=travel_poly_2.b_, 
            last_cn=travel_poly_2.c_, 
            T=self.T_)

        front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
        negative_steer_polynomials = self.negativePolynomials(new_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=negative_steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)

        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="ackermann/crab", parent_idx=0)

        self.node_lists_from_start_.append(new_node)

        return self.node_lists_from_start_
    
    def analyseCase6(self, vf, vr):

        self.start_node_ = self.makeInitNode(vf, np.deg2rad(90), vr, np.deg2rad(90), "differential")
        self.node_lists_from_start_.append(self.start_node_)

        last_node = self.start_node_

        front_travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        rear_travel_poly_2 = last_node.rear_wheel_.travel_polynomials_[-1]

        new_front_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=vf, 
            last_an=front_travel_poly_2.a_, 
            last_bn=front_travel_poly_2.b_, 
            last_cn=front_travel_poly_2.c_, 
            T=self.T_)
        new_rear_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
            value=vr, 
            last_an=rear_travel_poly_2.a_, 
            last_bn=rear_travel_poly_2.b_, 
            last_cn=rear_travel_poly_2.c_, 
            T=self.T_)
        differential_steer_polynomials = [Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_), Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_)]
        front_wheel = wheelInfo(travel_polynomials=new_front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=new_rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="differential/crab", parent_idx=0)
        
        self.node_lists_from_start_.append(new_node)
        return self.node_lists_from_start_

    def interpolateNodes(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode, num_interval_=100):
        
        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, num_interval_) 
        dt = np.average(np.diff(ts))
        nodes = []
        for i in range(2):
            for t in ts:
                front_wheel_travel_poly = to_node.front_wheel_.travel_polynomials_[i]
                front_wheel_steer_poly = to_node.front_wheel_.steer_polynomials_[i]
                rear_wheel_travel_poly = to_node.rear_wheel_.travel_polynomials_[i]
                rear_wheel_steer_poly = to_node.rear_wheel_.steer_polynomials_[i]
                front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
                front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
                rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
                rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_
                vx = 0.5 * (front_speed * math.cos(front_steer) + rear_speed*math.cos(rear_steer))
                vy = 0.5 * (front_speed * math.sin(front_steer) + rear_speed*math.sin(rear_steer))
                w = (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
                x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
                y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
                yaw = yaw + w * dt
                
                node = GeneralizedBicycleModelNode(
                    to_node.front_wheel_, to_node.rear_wheel_, 
                    from_node.time_stamp_ + (i*half_T) + (t/half_T), 
                    x, y, yaw, motion_mode=to_node.motion_mode_, parent_idx=None)
                nodes.append(node)
        return nodes
            
    def makeSwitchNodeFromCrab(self, last_node_idx, from_start_node:bool):
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        # check if possible to switch to ackermann: can "steer_f" and "steer_r" be 0 within a period T?
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        is_switch_to_ackermann_successful = self.rp_.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=np.deg2rad(0), 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_ackermann_successful:
            new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
                value=np.deg2rad(0), 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            if from_start_node:
                new_travel_polynomials = self.makePolynomials(
                    a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                    b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                    c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                    f_max=self.wheel_max_travel_speed_,
                    f_min=self.wheel_min_travel_speed_,
                    df_max=self.wheel_max_travel_speed_inc_rate_,
                    df_min=self.wheel_min_travel_speed_inc_rate_,
                    T=self.T_)
            else:
                new_travel_polynomials = self.makePolynomials(
                    a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                    b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                    c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                    f_max=self.wheel_min_travel_speed_,
                    f_min=-self.wheel_max_travel_speed_,
                    df_max=self.wheel_max_travel_speed_inc_rate_,
                    df_min=self.wheel_min_travel_speed_inc_rate_,
                    T=self.T_)
            front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="crab/ackermann", parent_idx=last_node_idx)
        # check if possible to switch to diff: can "steer_f" and "steer_r" be pi/2 within a period T?
        is_switch_to_differential_successful = self.rp_.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=np.deg2rad(90), 
            f_max=self.wheel_max_steer_angel_, 
            f_min=self.wheel_min_steer_angel_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_differential_successful:
            new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
                value=np.deg2rad(90), 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            if from_start_node:
                new_travel_polynomials = self.makePolynomials(
                    a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                    b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                    c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                    f_max=self.wheel_max_travel_speed_,
                    f_min=self.wheel_min_travel_speed_,
                    df_max=self.wheel_max_travel_speed_inc_rate_,
                    df_min=self.wheel_min_travel_speed_inc_rate_,
                    T=self.T_)
            else:
                new_travel_polynomials = self.makePolynomials(
                    a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                    b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                    c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                    f_max=self.wheel_min_travel_speed_,
                    f_min=-self.wheel_max_travel_speed_,
                    df_max=self.wheel_max_travel_speed_inc_rate_,
                    df_min=self.wheel_min_travel_speed_inc_rate_,
                    T=self.T_)
            front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="crab/differential", parent_idx=last_node_idx)

        if is_switch_to_ackermann_successful:
            return is_switch_to_ackermann_successful, new_node
        
        if is_switch_to_differential_successful:
            return is_switch_to_differential_successful, new_node

        return False, last_node

    def makeSwitchNodeFromAckermann(self, last_node_idx, from_start_node:bool):
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]

        # the name "_2" represents the latter poly in wheel_info.
        # check if possible to switch to crab: can "steer_f" and "steer_r" be 0 within a period T?
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        is_switch_to_crab_successful = self.rp_.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=np.deg2rad(0), 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_crab_successful:
            new_steer_polynomials = self.rp_.makePolynomialConvergeToValue(
                value=np.deg2rad(0), 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            if from_start_node:
                new_travel_polynomials = self.makePolynomials(
                    a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                    b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                    c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                    f_max=self.wheel_max_travel_speed_,
                    f_min=self.wheel_min_travel_speed_,
                    df_max=self.wheel_max_travel_speed_inc_rate_,
                    df_min=self.wheel_min_travel_speed_inc_rate_,
                    T=self.T_)
            else:
                new_travel_polynomials = self.makePolynomials(
                    a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                    b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                    c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                    f_max=self.wheel_min_travel_speed_,
                    f_min=-self.wheel_max_travel_speed_,
                    df_max=self.wheel_max_travel_speed_inc_rate_,
                    df_min=self.wheel_min_travel_speed_inc_rate_,
                    T=self.T_)
            front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            negative_steer_polynomials = self.negativePolynomials(new_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=negative_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="ackermann/crab", parent_idx=last_node_idx)

        if is_switch_to_crab_successful:
            return is_switch_to_crab_successful, new_node

        return False, last_node
    
    def makeSwitchNodeFromDifferential(self, last_node_idx, from_start_node:bool):
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]

        # the name "_2" represents the latter poly in wheel_info.
        # check if possible to switch to crab: can "vf" and "vr" be (vf + vr) / 2 within a period T?
        front_travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        rear_travel_poly_2 = last_node.rear_wheel_.travel_polynomials_[-1]

        vf = self.rp_.computeCn(front_travel_poly_2.a_, front_travel_poly_2.b_, front_travel_poly_2.c_, self.T_ / 2)
        vr = self.rp_.computeCn(rear_travel_poly_2.a_, rear_travel_poly_2.b_, rear_travel_poly_2.c_, self.T_ / 2)
        target_v = (vf + vr) / 2

        if from_start_node:
            flag_1 = self.rp_.canConvergeToValue(
                polynomial=front_travel_poly_2, 
                value=target_v, 
                f_max=self.wheel_max_travel_speed_, 
                f_min=self.wheel_min_travel_speed_, 
                df_max=self.wheel_max_travel_speed_inc_rate_, 
                df_min=self.wheel_min_travel_speed_inc_rate_, 
                T=self.T_)
            flag_2 = self.rp_.canConvergeToValue(
                polynomial=front_travel_poly_2, 
                value=target_v, 
                f_max=self.wheel_max_travel_speed_, 
                f_min=self.wheel_min_travel_speed_, 
                df_max=self.wheel_max_travel_speed_inc_rate_, 
                df_min=self.wheel_min_travel_speed_inc_rate_, 
                T=self.T_)
        else:
            flag_1 = self.rp_.canConvergeToValue(
                polynomial=front_travel_poly_2, 
                value=target_v, 
                f_max=self.wheel_min_travel_speed_, 
                f_min=-self.wheel_max_travel_speed_, 
                df_max=self.wheel_max_travel_speed_inc_rate_, 
                df_min=self.wheel_min_travel_speed_inc_rate_, 
                T=self.T_)
            flag_2 = self.rp_.canConvergeToValue(
                polynomial=front_travel_poly_2, 
                value=target_v, 
                f_max=self.wheel_min_travel_speed_, 
                f_min=-self.wheel_max_travel_speed_, 
                df_max=self.wheel_max_travel_speed_inc_rate_, 
                df_min=self.wheel_min_travel_speed_inc_rate_, 
                T=self.T_)
        is_switch_to_crab_successful = flag_1 & flag_2
        
        if is_switch_to_crab_successful:
            new_front_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
                value=np.deg2rad(0), 
                last_an=front_travel_poly_2.a_, 
                last_bn=front_travel_poly_2.b_, 
                last_cn=front_travel_poly_2.c_, 
                T=self.T_)
            new_rear_travel_polynomials = self.rp_.makePolynomialConvergeToValue(
                value=np.deg2rad(0), 
                last_an=rear_travel_poly_2.a_, 
                last_bn=rear_travel_poly_2.b_, 
                last_cn=rear_travel_poly_2.c_, 
                T=self.T_)
            differential_steer_polynomials = [Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_), Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_)]
            front_wheel = wheelInfo(travel_polynomials=new_front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="differential/crab", parent_idx=last_node_idx)

        if is_switch_to_crab_successful:
            return is_switch_to_crab_successful, new_node

        return False, last_node

    def makeCrabMotionNode(self, last_node_idx, from_start_node:bool) -> GeneralizedBicycleModelNode:
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]

        # Check crab condition: vf=vr, sf=sr (as well as dv, ds)
        v_check, vf, vr = self.checkFunctionInitValueEquivalentCondition(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1])
        assert v_check, "Crab - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = self.checkDerivativeFunctionInitValueEquivalentCondition(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1])
        assert dv_check, "Crab - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = self.checkFunctionInitValueEquivalentCondition(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1])
        assert s_check, "Crab - steer error: %f != %f"%(sf, sr)
        ds_check, dsf, dsr = self.checkDerivativeFunctionInitValueEquivalentCondition(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1])
        assert ds_check, "Crab - steer derivative error: %f != %f"%(dsf, dsr)

        # make wheel polynomials
        if from_start_node:
            travel_polynomials = self.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
        else:
            travel_polynomials = self.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_min_travel_speed_,
                f_min=-self.wheel_max_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
        steer_polynomials = self.makePolynomials(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_,
            f_min=self.wheel_min_steer_angel_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_
        )
        front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="crab", parent_idx=last_node_idx)
        
        return new_node

    def makeDifferentialMotionNode(self, last_node_idx, from_start_node:bool) -> GeneralizedBicycleModelNode:
        
        def makeInitNode(init_node:GeneralizedBicycleModelNode):
            travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
            steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(90))]
            front_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            rear_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            return GeneralizedBicycleModelNode(
                front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=init_node.time_stamp_,
                x=init_node.x_, y=init_node.y_, yaw=init_node.yaw_, motion_mode="None", parent_idx=None)

        def generateDifferentialSteerPolynomial(poly:Polynomial, half_T):
            cn = self.rp_.computeCn(poly.a_, poly.b_, poly.c_, half_T)
            bn = self.rp_.computeBn(poly.a_, poly.b_, half_T)
            an = 0
            return Polynomial(an, bn, cn)

        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]
        
        if last_node_idx == 0:
            # We need this, cuz the init wheel_infos of start_node & goal_node are not suitable for differential mode.
            last_node = makeInitNode(last_node)

        # check diff condition (sf = sr = 90 deg, dsf = dsr = 0)
        s_check, s, _ = self.checkFunctionInitValueEquivalentCondition(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_))
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = self.checkDerivativeFunctionInitValueEquivalentCondition(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_))
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        s_check, s, _ = self.checkFunctionInitValueEquivalentCondition(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_))
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = self.checkDerivativeFunctionInitValueEquivalentCondition(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_))
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        
        # make wheel polynomials
        if from_start_node:
            front_travel_polynomials = self.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
            rear_travel_polynomials = self.makePolynomials(
                a0=last_node.rear_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.rear_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.rear_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
        else:
            front_travel_polynomials = self.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_min_travel_speed_,
                f_min=-self.wheel_max_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
            rear_travel_polynomials = self.makePolynomials(
                a0=last_node.rear_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.rear_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.rear_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_min_travel_speed_,
                f_min=-self.wheel_max_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )

        differential_steer_polynomial = generateDifferentialSteerPolynomial(last_node.front_wheel_.steer_polynomials_[-1], self.T_ / 2)
        differential_steer_polynomials = [differential_steer_polynomial, differential_steer_polynomial]
        front_wheel = wheelInfo(travel_polynomials=front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="differential", parent_idx=last_node_idx)
        
        return new_node

    def makeAckermannSteeringMotionNode(self, last_node_idx, from_start_node:bool) -> GeneralizedBicycleModelNode:
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]

        # Check ackermann condition: vf=vr, sf=-sr (as well as dv, ds)
        v_check, vf, vr = self.checkFunctionInitValueEquivalentCondition(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1])
        assert v_check, "Ackermann - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = self.checkDerivativeFunctionInitValueEquivalentCondition(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1])
        assert dv_check, "Ackermann - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = self.checkFunctionInitValueEquivalentCondition(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], True)
        assert s_check, "Ackermann - steer error: %f != %f"%(sf, -sr)
        ds_check, dsf, dsr = self.checkDerivativeFunctionInitValueEquivalentCondition(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], True)
        assert ds_check, "Ackermann - steer derivative error: %f != %f"%(dsf, -dsr)

        # make wheel polynomials
        if from_start_node:
            travel_polynomials = self.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
        else:
            travel_polynomials = self.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_min_travel_speed_,
                f_min=-self.wheel_max_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_
            )
        steer_polynomials = self.makePolynomials(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_for_ackermann_,
            f_min=self.wheel_min_steer_angel_for_ackermann_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_
        )
        front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
        negative_steer_polynomials = self.negativePolynomials(steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=negative_steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="ackermann", parent_idx=last_node_idx)
        
        return new_node

    def computeNextNodePose(self, last_x:float, last_y:float, last_yaw:float, front_wheel:wheelInfo, rear_wheel:wheelInfo, T:float, num_interval=99):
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
                w = (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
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
    
    def checkFunctionInitValueEquivalentCondition(self, poly_1:Polynomial, poly_2:Polynomial, negative_equivalent=False):

        def ignoreNumericalError(val):
            if val < 1e-8 and val > 0:
                return 0
            elif val < 0 and val > -1e-8:
                return 0
            else:
                return val

        half_T = self.T_ / 2

        if not negative_equivalent:
            f0_1 = self.rp_.computeValueAtSpecifiedTime(poly_1, half_T)
            f0_2 = self.rp_.computeValueAtSpecifiedTime(poly_2, half_T)
            err = f0_1 - f0_2
            err = ignoreNumericalError(err)
            return err == 0, f0_1, f0_2
        else:
            f0_1 = self.rp_.computeValueAtSpecifiedTime(poly_1, half_T)
            f0_2 = self.rp_.computeValueAtSpecifiedTime(poly_2, half_T)
            err = f0_1 + f0_2
            err = ignoreNumericalError(err)
            return err == 0, f0_1, f0_2
        
    def checkDerivativeFunctionInitValueEquivalentCondition(self, poly_1:Polynomial, poly_2:Polynomial, negative_equivalent=False):
        
        def ignoreNumericalError(val):
            if val < 1e-8 and val > 0:
                return 0
            elif val < 0 and val > -1e-8:
                return 0
            else:
                return val
        
        half_T = self.T_ / 2

        if not negative_equivalent:
            df0_1 = self.rp_.computeDerivativeValueAtSpecifiedTime(poly_1, half_T)
            df0_2 = self.rp_.computeDerivativeValueAtSpecifiedTime(poly_2, half_T)
            err = df0_1 - df0_2
            err = ignoreNumericalError(err)
            return err == 0, df0_1, df0_2
        else:
            df0_1 = self.rp_.computeDerivativeValueAtSpecifiedTime(poly_1, half_T)
            df0_2 = self.rp_.computeDerivativeValueAtSpecifiedTime(poly_2, half_T)
            err = df0_1 + df0_2
            err = ignoreNumericalError(err)
            return err == 0, df0_1, df0_2


def analyseCase4InDiscreteSpace(num):
    ac = AreaCalculation()
    ratio = np.linspace(0, 1, num)
    velocities = []
    areas = []
    for r in ratio:
        p = Planner()
        vf = p.wheel_max_travel_speed_ * r
        vr = 0.0
        nodes = p.analyseCase4(vf=vf, vr=vr)
        interpolated_nodes = p.interpolateNodes(nodes[0], nodes[1])
        area = ac.getArea(interpolated_nodes)
        areas.append(area)
        dv = (vf - vr)
        velocities.append(dv)
    return velocities, areas

def analyseCase3InDiscreteSpace(num):
    ac = AreaCalculation()
    ratio = np.linspace(0, 1, num)
    velocities = []
    areas = []
    for r in ratio:
        p = Planner()
        v = p.wheel_max_travel_speed_ * r
        nodes = p.analyseCase3(v=v)
        interpolated_nodes = p.interpolateNodes(nodes[0], nodes[1])
        area = ac.getArea(interpolated_nodes)
        areas.append(area)
        velocities.append(v)
    return velocities, areas

def analyseCase2InDiscreteSpace(num):
    ac = AreaCalculation()
    ratio = np.linspace(0, 1, num)
    velocities = []
    areas = []
    for r in ratio:
        p = Planner()
        v = p.wheel_max_travel_speed_ * r
        nodes = p.analyseCase2(v=v)
        interpolated_nodes = p.interpolateNodes(nodes[0], nodes[1])
        area = ac.getArea(interpolated_nodes)
        areas.append(area)
        velocities.append(v)
    return velocities, areas

def analyseCase1InDiscreteSpace(num):
    ac = AreaCalculation()
    ratio = np.linspace(0, 1, num)
    velocities = []
    areas = []
    for r in ratio:
        p = Planner()
        v = p.wheel_max_travel_speed_ * r
        nodes = p.analyseCase1(v=v)
        interpolated_nodes = p.interpolateNodes(nodes[0], nodes[1])
        area = ac.getArea(interpolated_nodes)
        areas.append(area)
        velocities.append(v)
    return velocities, areas

def analyseCase5InDiscreteSpace(num):
    ac = AreaCalculation()
    ratio = np.linspace(0, 1, num)
    thetas = []
    yaws = []
    areas = []
    for r in ratio:
        p = Planner()
        # p.wheel_max_steer_angel_for_ackermann_ is 45 deg.
        theta_in_deg = 45 * r
        nodes = p.analyseCase5(theta_in_deg)
        dyaw = nodes[1].yaw_ - nodes[0].yaw_ 
        interpolated_nodes = p.interpolateNodes(nodes[0], nodes[1])
        area = ac.getArea(interpolated_nodes)
        areas.append(area)
        thetas.append(theta_in_deg)
        yaws.append(dyaw)
    return thetas, areas, yaws

def analyseCase6InDiscreteSpace(num):
    ac = AreaCalculation()
    ratio = np.linspace(0, 1, num)
    velocities = []
    yaws = []
    areas = []
    for r in ratio:
        p = Planner()
        vf = p.max_travel_speed_
        vr = p.max_travel_speed_ * r
        nodes = p.analyseCase6(vf, vr)
        dyaw = nodes[1].yaw_ - nodes[0].yaw_ 
        interpolated_nodes = p.interpolateNodes(nodes[0], nodes[1])
        area = ac.getArea(interpolated_nodes)
        areas.append(area)
        dv = vf - vr
        velocities.append(dv)
        yaws.append(dyaw)
    return velocities, areas, yaws

def case5():
    p = Planner()
    viz = Visualization()
    theta_in_deg = 45
    nodes = p.analyseCase5(theta_in_deg)
    viz.plotPath(nodes)
    viz.vizOn()
    
def case6():
    p = Planner()
    viz = Visualization()
    vf = 0.47
    vr = 0.3
    nodes = p.analyseCase6(vf, vr)
    viz.plotPath(nodes)
    viz.vizOn()

if __name__ == "__main__":
    # velocities4, areas4 = analyseCase4InDiscreteSpace(100)
    # velocities3, areas3 = analyseCase3InDiscreteSpace(100)
    # velocities2, areas2 = analyseCase2InDiscreteSpace(100)
    # velocities1, areas1 = analyseCase1InDiscreteSpace(100)

    # plt.plot(velocities4, areas4, label='Case4: Differential to Crab', color='red')
    # plt.plot(velocities3, areas3, label='Case3: Crab to Differential', color='blue')
    # plt.plot(velocities2, areas2, label='Case2: Ackermann to Crab', color='green')
    # plt.plot(velocities1, areas1, label='Case1: Crab to Ackermann', color='orange')
    # plt.legend()
    # plt.xlabel("Velocity")
    # plt.ylabel("Moved Area")
    # plt.show()
    
    # thetas5, areas5, yaws5 = analyseCase5InDiscreteSpace(100)
    # plt.plot(thetas5, areas5, 'k-')
    # plt.xlabel("Theta (deg)")
    # plt.ylabel("Moved Area")
    # plt.figure()
    # plt.plot(thetas5, yaws5, 'k-')
    # plt.xlabel("Theta (deg)")
    # plt.ylabel("Orientation Changed")
    # plt.show()

    thetas6, areas6, yaws6 = analyseCase6InDiscreteSpace(100)
    plt.plot(thetas6, areas6, 'k-')
    plt.xlabel("Velocity Difference Between 2 Wheels")
    plt.ylabel("Moved Area")
    plt.figure()
    plt.plot(thetas6, yaws6, 'k-')
    plt.xlabel("Velocity Difference Between 2 Wheels")
    plt.ylabel("Orientation Changed")
    plt.show()