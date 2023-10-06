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
from map_server import MapServer
from bresenham import bresenham

class Planner:
    def __init__(self) -> None:

        self.node_lists_from_start_ = []
        self.node_lists_from_goal_ = []
        self.tree_connection_dist_ = 5

        self.final_trajectory_ = []
        self.map_ = None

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

    def addStaticMap(self, map_server:MapServer):
        self.map_ = map_server

    def makePlan(self, start_node:GeneralizedBicycleModelNode, goal_node: GeneralizedBicycleModelNode):
        self.start_node_ = start_node
        self.goal_node_ = goal_node
        # add start node to lists
        self.node_lists_from_start_.append(self.start_node_)
        self.node_lists_from_goal_.append(self.goal_node_)


        for i in range(self.iteration_nums_):

            # from start
            # Step 1 : sample
            sample = self.sample(from_start_node=True)
            # Step 2 : find nearest node
            nearest_node_idx = self.findNearestNodeIndex(sample=sample, from_start_node=True)
            # Step 3 : node expansion
            # self.nodeExpand(nearest_node_idx=nearest_node_idx, from_start_node=True)
            self.nodeExpandSingleMode(nearest_node_idx=nearest_node_idx, from_start_node=True, mode_used="ackermann")

            # # from goal
            # # Step 1 : sample
            # sample = self.sample(from_start_node=False)
            # # Step 2 : find nearest node
            # nearest_node_idx = self.findNearestNodeIndex(sample=sample, from_start_node=False)
            # # Step 3 : node expansion
            # self.nodeExpand(nearest_node_idx=nearest_node_idx, from_start_node=False)

            # # Check connection
            # if self.checkConnection():
            #     break

            if self.checkGoalReached():
                print("Goal Reached.")
                self.goal_reached_ = True
                self.final_trajectory_ = self.getFinalSolutionFromStartNodeLists(self.node_lists_from_start_[-1])
                break

        return self.node_lists_from_start_, self.node_lists_from_goal_

    def sample(self, from_start_node:bool):
        
        # 0.3 should be an user-defined param
        if random.randint(0, 100) > 0.3:
            sample = [  random.uniform(self.search_area_[0][0], self.search_area_[0][1]),
                        random.uniform(self.search_area_[1][0], self.search_area_[1][1])    ]
        else:
            if from_start_node:
                sample = [self.goal_node_.x_, self.goal_node_.y_]
            else:
                sample = [self.start_node_.x_, self.start_node_.y_]
        
        return sample

    def findNearestNodeIndex(self, sample, from_start_node:bool):

        if from_start_node:
            dist_list = [(node.x_ - sample[0]) ** 2 + (node.y_ - sample[1]) ** 2
                    for node in self.node_lists_from_start_]
            idx = dist_list.index(min(dist_list))
        else:
            dist_list = [(node.x_ - sample[0]) ** 2 + (node.y_ - sample[1]) ** 2
                    for node in self.node_lists_from_goal_]
            idx = dist_list.index(min(dist_list))
        return idx
    
    def getNodeType(self, idx, from_start_node:bool) -> str:

        if from_start_node:
            node = self.node_lists_from_start_[idx]
        else:
            node = self.node_lists_from_goal_[idx]
        return node.motion_mode_
    
    def nodeExpand(self, nearest_node_idx, from_start_node:bool):

        # Maybe we can design another "prepare node" type.
        
        if from_start_node:
            last_node = self.node_lists_from_start_[nearest_node_idx]
            last_node_type = self.getNodeType(nearest_node_idx, from_start_node)
        else:
            last_node = self.node_lists_from_goal_[nearest_node_idx]
            last_node_type = self.getNodeType(nearest_node_idx, from_start_node)

        if last_node_type == "crab":
            # check if possible to switch mode
            # if possible, randomly select switch or remain crab.
            can_switch, switch_node = self.makeSwitchNodeFromCrab(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            if can_switch:
                new_node = new_node if random.random() > 0.5 else switch_node
        
        elif last_node_type == "ackermann":
            # check if possible to switch mode
            # if possible, randomly select switch or remain ackermann.
            can_switch, switch_node = self.makeSwitchNodeFromAckermann(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            if can_switch:
                new_node = new_node if random.random() > 0.5 else switch_node

        elif last_node_type == "differential":
            # check if possible to switch mode
            # if possible, randomly select switch or remain differential.
            can_switch, switch_node = self.makeSwitchNodeFromDifferential(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            if can_switch:
                new_node = new_node if random.random() > 0.5 else switch_node

        elif last_node_type == "crab/ackermann":
            crab_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            ackermann_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = crab_node if random.random() > 0.5 else ackermann_node

        elif last_node_type == "crab/differential":
            crab_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            differential_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = crab_node if random.random() > 0.5 else differential_node

        elif last_node_type == "ackermann/crab":
            crab_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            ackermann_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = crab_node if random.random() > 0.5 else ackermann_node

        elif last_node_type == "differential/crab":
            crab_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            differential_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            new_node = crab_node if random.random() > 0.5 else differential_node
        
        else:
            # this should be the first node from two sets.
            # so just randomly select one mode.
            prob = random.random()
            if prob > 0.66:
                new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            elif prob < 0.34:
                new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            else:
                new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)

        if from_start_node:
            self.node_lists_from_start_.append(new_node)
        else:
            self.node_lists_from_goal_.append(new_node)

    def nodeExpandSingleMode(self, nearest_node_idx, from_start_node:bool, mode_used:str):

        # Maybe we can design another "prepare node" type.
        
        if from_start_node:
            last_node = self.node_lists_from_start_[nearest_node_idx]
            last_node_type = self.getNodeType(nearest_node_idx, from_start_node)
        else:
            last_node = self.node_lists_from_goal_[nearest_node_idx]
            last_node_type = self.getNodeType(nearest_node_idx, from_start_node)

        if last_node_type == "crab":
            new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
        
        elif last_node_type == "ackermann":
            new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)

        elif last_node_type == "differential":
            new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
        
        else:
            if mode_used == "crab":
                new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            if mode_used == "ackermann":
                new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            if mode_used == "differential":
                new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)

        if self.checkNodeCollision(new_node, from_start_node):
            return

        if from_start_node:
            self.node_lists_from_start_.append(new_node)
        else:
            self.node_lists_from_goal_.append(new_node)
    
    def checkNodeCollision(self, current_node:GeneralizedBicycleModelNode, from_start_node:bool):

        def checkCenterPostionCollision(x, y):
            x_grid, y_grid = self.map_.transformPositionToMapGrid(x, y)
            return self.map_.checkCollision(x_grid, y_grid)

        def checkVehicleGeometryCollision(x, y, yaw, length=1.5, width=0.6):
            x1 = (length / 2)*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
            y1 = (length / 2)*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
            x2 = ((-1)*(length / 2))*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
            y2 = ((-1)*(length / 2))*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
            x3 = ((-1)*(length / 2))*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
            y3 = ((-1)*(length / 2))*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
            x4 = (length / 2)*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
            y4 = (length / 2)*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
            
            x1_grid, y1_grid = self.map_.transformPositionToMapGrid(x1, y1)
            x2_grid, y2_grid = self.map_.transformPositionToMapGrid(x2, y2)
            x3_grid, y3_grid = self.map_.transformPositionToMapGrid(x3, y3)
            x4_grid, y4_grid = self.map_.transformPositionToMapGrid(x4, y4)
            
            contour = []
            contour = contour + list(bresenham(x1_grid, y1_grid, x2_grid, y2_grid))
            contour = contour + list(bresenham(x2_grid, y2_grid, x3_grid, y3_grid))
            contour = contour + list(bresenham(x3_grid, y3_grid, x4_grid, y4_grid))
            contour = contour + list(bresenham(x4_grid, y4_grid, x1_grid, y1_grid))
            for x_grid, y_grid in contour:
                if self.map_.checkCollision(x_grid, y_grid):
                    return True
            return False
            

        def getTraversedPoses(from_node:GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode, num_interval=20):
            x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
            half_T = self.T_ / 2
            ts = np.linspace(0, half_T, 20) 
            dt = np.average(np.diff(ts))
            xs = [x]
            ys = [y]
            yaws = [yaw]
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
                    xs.append(x)
                    ys.append(y)
                    yaws.append(yaw)
            return xs, ys, yaws

        last_node = self.node_lists_from_start_[current_node.parent_idx_] if from_start_node else self.node_lists_from_goal_[current_node.parent_idx_]
        # step1 看current_node中心點是否黑色區域
        if checkCenterPostionCollision(current_node.x_, current_node.y_):
            return True
        # step2 看current_node車輪廓是否黑色區域（利用Bresenham方法）
        if checkVehicleGeometryCollision(current_node.x_, current_node.y_, current_node.yaw_):
            return True
        # # step3 看插值點中心是否黑色區域＆車輪廓是否黑色區域（插值點數量不用太多）
        # xs, ys, yaws = getTraversedPoses(last_node, current_node)
        # for x, y, yaw in zip(xs, ys, yaws):
        #     if checkPositionCollision(x, y):
        #         return True
        #     traversed_node_contour_points = getVehicleContourPoints(x, y, yaw)
        #     for contour_point_x, contour_point_y in traversed_node_contour_points:
        #         if checkPositionCollision(contour_point_x, contour_point_y):
        #             return True
        return False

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

    def computeNextNodePose(self, last_x:float, last_y:float, last_yaw:float, front_wheel:wheelInfo, rear_wheel:wheelInfo, T:float, num_interval=100):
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

    def checkConnection(self):
        
        dist_list = [math.sqrt((node.x_ - self.node_lists_from_goal_[-1].x_)**2 + (node.y_ - self.node_lists_from_goal_[-1].y_)**2)
                for node in self.node_lists_from_start_]
        
        if min(dist_list) < self.tree_connection_dist_:
            
            idx = dist_list.index(min(dist_list))
            connection_node = copy.deepcopy(self.node_lists_from_start_[idx])
            self.getFinalSolutionFromTwoNodeLists(connect_node_in_start_list=connection_node, connect_node_in_goal_list=self.node_lists_from_goal_[-1])
            connection_node.motion_mode_ = "connection"
            connection_node.parent_idx_ = len(self.node_lists_from_goal_) - 1
            self.node_lists_from_goal_.append(connection_node)
            return True
        else:
            return False

    def checkGoalReached(self):

        node = self.node_lists_from_start_[-1]
        dist = (node.x_ - self.goal_node_.x_)**2 + (node.y_ - self.goal_node_.y_)**2
        return dist <= self.tolerance_**2
        
    def getFinalSolutionFromStartNodeLists(self, terminated_node:GeneralizedBicycleModelNode):
        
        solution = []
        node_in_start_list = copy.deepcopy(terminated_node)
        while not node_in_start_list.parent_idx_ == None:
            solution.append(node_in_start_list)
            node_in_start_list = self.node_lists_from_start_[node_in_start_list.parent_idx_]
        solution.append(self.start_node_)
        solution.reverse()
        return solution
    
    def getFinalSolutionFromTwoNodeLists(self, connect_node_in_start_list:GeneralizedBicycleModelNode, connect_node_in_goal_list:GeneralizedBicycleModelNode):

        def transformSpeedPolynomialForNodeInGoalList(speed_poly: Polynomial):
            half_T = self.T_ / 2
            new_poly = self.rp_.leftTranslationByT(speed_poly, half_T)
            new_poly = self.rp_.reflectWithRespectToYaxis(new_poly)
            new_poly = self.rp_.reflectWithRespectToXaxis(new_poly)
            return new_poly
        
        def transformSteerPolynomialForNodeInGoalList(steer_poly: Polynomial):
            half_T = self.T_ / 2
            new_poly = self.rp_.leftTranslationByT(steer_poly, half_T)
            new_poly = self.rp_.reflectWithRespectToYaxis(new_poly)
            return new_poly

        solution = []
        node_in_start_list = copy.deepcopy(connect_node_in_start_list)
        node_in_goal_list = copy.deepcopy(connect_node_in_goal_list)
        while not node_in_start_list.parent_idx_ == None:
            
            solution.append(node_in_start_list)
            node_in_start_list = self.node_lists_from_start_[node_in_start_list.parent_idx_]

        solution.append(self.start_node_)
        solution.reverse()

        for i, node in enumerate(solution):
            # Cuz there's no parent_idx for first node, so just append it only.
            if i == 0:
                self.final_trajectory_.append(node)
                continue
            node.parent_idx_ = i-1
            self.final_trajectory_.append(node)

        """
        目前上半部只設計了 from_start_path 的答案塞進 solution 中。
        目前下半部只設計了 from_goal_path 的答案塞進 solution 中。
        ---
        中間的 connection_nodes 還沒有設計出邏輯，所以還不能實做。
        """

        while not node_in_goal_list.parent_idx_ == None:
            # In from_goal_path, we select current and target nodes to generate a new node that follows from_start_path type.
            # Current Node: we take polynomials from this node.
            # Target Node: we take poses from this node.

            # do we need deep copy here?
            current_node = node_in_goal_list
            target_node = self.node_lists_from_goal_[current_node.parent_idx_]

            front_wheel_travel_poly_1 = transformSpeedPolynomialForNodeInGoalList(current_node.front_wheel_.travel_polynomials_[1])
            front_wheel_travel_poly_2 = transformSpeedPolynomialForNodeInGoalList(current_node.front_wheel_.travel_polynomials_[0])
            front_wheel_steer_poly_1 = transformSteerPolynomialForNodeInGoalList(current_node.front_wheel_.steer_polynomials_[1])
            front_wheel_steer_poly_2 = transformSteerPolynomialForNodeInGoalList(current_node.front_wheel_.steer_polynomials_[0])
            front_wheel_info = wheelInfo([front_wheel_travel_poly_1, front_wheel_travel_poly_2], [front_wheel_steer_poly_1, front_wheel_steer_poly_2])

            rear_wheel_travel_poly_1 = transformSpeedPolynomialForNodeInGoalList(current_node.rear_wheel_.travel_polynomials_[1])
            rear_wheel_travel_poly_2 = transformSpeedPolynomialForNodeInGoalList(current_node.rear_wheel_.travel_polynomials_[0])
            rear_wheel_steer_poly_1 = transformSteerPolynomialForNodeInGoalList(current_node.rear_wheel_.steer_polynomials_[1])
            rear_wheel_steer_poly_2 = transformSteerPolynomialForNodeInGoalList(current_node.rear_wheel_.steer_polynomials_[0])
            rear_wheel_info = wheelInfo([rear_wheel_travel_poly_1, rear_wheel_travel_poly_2], [rear_wheel_steer_poly_1, rear_wheel_steer_poly_2])

            # How to design time_stamp & parent_idx ?
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel_info,
                rear_wheel=rear_wheel_info,
                time_stamp=0,
                x=target_node.x_,
                y=target_node.y_,
                yaw=target_node.yaw_,
                motion_mode=current_node.motion_mode_,
                parent_idx=0
            )

            # append into solution.
            solution.append(new_node)

            # move to next node.
            node_in_goal_list = target_node
            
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

# -----------------------------Functions-----------------------------

def makeStartNode() -> GeneralizedBicycleModelNode:
    
    front_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    front_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    front_wheel_info = wheelInfo(travel_polynomials=front_wheel_travel_polynomials, steer_polynomials=front_wheel_steer_polynomials)
    rear_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    rear_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    rear_wheel_info = wheelInfo(travel_polynomials=rear_wheel_travel_polynomials, steer_polynomials=rear_wheel_steer_polynomials)
    time_stamp = 0
    x, y, yaw = 0, 0, 0
    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None", parent_idx=None)

def makeGoalNode() -> GeneralizedBicycleModelNode:
    
    front_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    front_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    front_wheel_info = wheelInfo(travel_polynomials=front_wheel_travel_polynomials, steer_polynomials=front_wheel_steer_polynomials)
    rear_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    rear_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    rear_wheel_info = wheelInfo(travel_polynomials=rear_wheel_travel_polynomials, steer_polynomials=rear_wheel_steer_polynomials)
    time_stamp = 0
    x, y, yaw = 8.18, 15.18, 0
    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None", parent_idx=None)

def makeMap() -> MapServer:
    map_server = MapServer()
    map_server.loadMapImage("map.png", [0, 0], 0.05)
    return map_server

def main1():
    p = Planner()
    viz = Visualization()
    w = Writer()

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    map_server = makeMap()
    p.addStaticMap(map_server)

    node_lists_from_start, node_lists_from_goal = p.makePlan(start_node=start_node, goal_node=goal_node)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
    viz.plotPath(node_lists=node_lists_from_start)
    if p.goal_reached_:
        # viz.markAnswerNodes(p.final_trajectory_)
        viz.plotVehicle(p.final_trajectory_)
        w.saveTrajectoryAsCSV(trajectory=p.final_trajectory_)
    viz.vizOn()


if __name__ == '__main__' :

    main1()
