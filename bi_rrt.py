#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import random
import math
import copy
import time
import matplotlib.pyplot as plt
import numpy as np
from general_bicycle_model import GeneralBicycleModel
import csv
from generate_random_polynomial import RandomPolynomial

class Obstacle:
    def __init__(self, x:float, y:float, radius:float, flation_dist:float) -> None:
        # Assume it's a circle-shaped obstacle.
        self.x_ = x
        self.y_ = y
        self.radius_ = radius
        self.flation_dist_ = flation_dist

    def checkCollision(self, robot_x:float, robot_y:float) -> bool:

        dist = math.sqrt((robot_x - self.x_)**2 + (robot_y - self.y_)**2)
        if dist < self.radius_ + self.flation_dist_:
            return True
        else:
            return False

class Polynomial:
    def __init__(self, a, b, c) -> None:
        self.a = a
        self.b = b
        self.c = c

class wheelInfo:
    def __init__(self, travel_polynomial, steer_polynomial) -> None:
        self.travel_polynomial_ = travel_polynomial
        self.steer_polynomial_ = steer_polynomial

class GeneralizedBicycleModelNode:
    def __init__(self, 
                 front_wheel:wheelInfo, 
                 rear_wheel:wheelInfo, 
                 time_stamp:int, 
                 x:float, y:float, yaw:float,
                 vx:float, vy:float, w:float,
                 motion_mode:str,
                 parent_idx) -> None:
        self.front_wheel_ = front_wheel
        self.rear_wheel_ = rear_wheel
        self.time_stamp_ = time_stamp
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.vx_ = vx
        self.vy_ = vy
        self.w_ = w
        self.motion_mode_ = motion_mode
        self.parent_idx_ = parent_idx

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
        self.gbm_ = GeneralBicycleModel(0.5, 0, -0.5, 0)
        self.max_travel_speed_ = 0.5
        self.max_steer_angle_per_loop_ = math.pi / 180 * 20
        self.travel_speed_inc_rate_ = 0.2
        self.steer_angle_inc_rate_ = np.deg2rad(30)
        self.dt_ = 0.2
        self.search_area_ = [[-10,100], [-10,100]]
        self.tolerance_ = 1
        self.iteration_nums_ = 1000

    def addObstacles(self, obs:Obstacle):
        self.obstacle_lists.append(obs)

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
            self.nodeExpand(nearest_node_idx=nearest_node_idx, from_start_node=True)

            # from goal
            # Step 1 : sample
            sample = self.sample(from_start_node=False)
            # Step 2 : find nearest node
            nearest_node_idx = self.findNearestNodeIndex(sample=sample, from_start_node=False)
            # Step 3 : node expansion
            self.nodeExpand(nearest_node_idx=nearest_node_idx, from_start_node=False)

            # Check connection
            if self.checkConnection():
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

        mode_select = random.uniform(0.0, 0.99)
        if mode_select < 0.1:
            # This prob is for "reset", 
            # node expand can start from any type of node with adding a prepare node before the new_node.
            pass
        
        if from_start_node:
            last_node = self.node_lists_from_start_[nearest_node_idx]
            last_node_type = self.getNodeType(nearest_node_idx, from_start_node)
        else:
            last_node = self.node_lists_from_goal_[nearest_node_idx]
            last_node_type = self.getNodeType(nearest_node_idx, from_start_node)

        if last_node_type == "crab":
            # Can swith to diff or ackermann or remain crab
            can_switch_to_diff, can_switch_to_ackermann = self.canCrabSwitchMode(last_node)
            if can_switch_to_diff:
                if random.uniform(0.0, 1.0) > 0.5:
                    new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
                else:
                    new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            elif can_switch_to_ackermann:
                if random.uniform(0.0, 1.0) > 0.5:
                    new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
                else:
                    new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            else:
                new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)

        if last_node_type == "diff":
            # can switch to crab or remain diff
            can_switch_to_crab = self.canDifferentialSwitchMode(last_node)
            if can_switch_to_crab:
                if random.uniform(0.0, 1.0) > 0.5:
                    new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
                else:
                    new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            else:
                new_node = self.makeDifferentialMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)

        if last_node_type == "ackermann":
            # can switch to crab or remain ackermann
            can_switch_to_crab = self.canAckermannSwitchMode(last_node)
            if can_switch_to_crab:
                if random.uniform(0.0, 1.0) > 0.5:
                    new_node = self.makeCrabMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
                else:
                    new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)
            else:
                new_node = self.makeAckermannSteeringMotionNode(last_node_idx=nearest_node_idx, from_start_node=from_start_node)

        # check obs collision
        for obs in self.obstacle_lists:
            if obs.checkCollision(new_node.x_, new_node.y_):
                return
            
        if from_start_node:
            self.node_lists_from_start_.append(new_node)
        else:
            self.node_lists_from_goal_.append(new_node)

    def canCrabSwitchMode(self, node):

        can_switch_to_diff = False
        can_switch_to_ackermann = False

        # Cuz in crab the info of front_wheel is the same as the one of rear_wheel,
        # we can use the front_wheel's info only to check the switch logic.
        front_wheel = node.front_wheel_

        if (front_wheel.steer_angle_ + self.steer_angle_inc_rate_ * self.dt_ >=  math.pi/2 or
            front_wheel.steer_angle_ - self.steer_angle_inc_rate_ * self.dt_ <= -math.pi/2):
           can_switch_to_diff = True

        if front_wheel.steer_angle_ >= 0:
            if front_wheel.steer_angle_ - self.steer_angle_inc_rate_ * self.dt_ <= 0:
                can_switch_to_ackermann = True
        else:
            if front_wheel.steer_angle_ + self.steer_angle_inc_rate_ * self.dt_ >= 0:
                can_switch_to_ackermann = True

        return can_switch_to_diff, can_switch_to_ackermann
    
    def canAckermannSwitchMode(self, node):
        
        can_switch_to_crab = False

        front_wheel = node.front_wheel_
        rear_wheel = node.rear_wheel_

        dsteer = abs(front_wheel.steer_angle_ - rear_wheel.steer_angle_)
        if dsteer <= 2 * self.steer_angle_inc_rate_ * self.dt_:
            can_switch_to_crab = True

        return can_switch_to_crab
    
    def canDifferentialSwitchMode(self, node):

        can_switch_to_crab = False

        front_wheel = node.front_wheel_
        rear_wheel = node.rear_wheel_

        dspeed = abs(front_wheel.travel_speed_ - rear_wheel.travel_speed_)
        if dspeed <= 2 * self.travel_speed_inc_rate_ * self.dt_:
            can_switch_to_crab = True

        return can_switch_to_crab

    def makeCrabMotionNode(self, last_node_idx, from_start_node:bool) -> GeneralizedBicycleModelNode:
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]



        # 1. 先拿前一個節點的函數
        # 2. 用Generate_random_polynomial的方法來造 2 個函數（看要不要寫成 call 1 次就會吐2個set）
        # 3. 然後餵進去給 computeNextNodePose
        # 4. 最後做成New Node
        # make vel
        steer_angle = random.uniform(np.max([last_node.front_wheel_.steer_angle_, last_node.rear_wheel_.steer_angle_]) - self.max_steer_angle_per_loop_,
                                     np.min([last_node.front_wheel_.steer_angle_, last_node.rear_wheel_.steer_angle_]) + self.max_steer_angle_per_loop_)
        # travel_speed = random.uniform(np.max([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) - 0.1,
        #                               np.min([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) + 0.1)
        
        if from_start_node:
            travel_speed = random.uniform(0, self.max_travel_speed_)
        else:
            travel_speed = random.uniform(0, -self.max_travel_speed_)

        # compute wheel info
        front_wheel = wheelInfo(travel_speed=travel_speed, steer_angle=steer_angle)
        rear_wheel = wheelInfo(travel_speed=travel_speed, steer_angle=steer_angle)
        
        # compute robot vel
        robot_vx, robot_vy, robot_w = self.gbm_.computeSystemCommand(
            front_speed=front_wheel.travel_speed_,
            front_steer=front_wheel.steer_angle_,
            rear_speed=rear_wheel.travel_speed_,
            rear_steer=rear_wheel.steer_angle_
        )
        assert abs(robot_w) < 1e-3, "Robot W should be zero."
        
        # compute time needed
        dt = self.fixed_length_ / math.sqrt(robot_vx**2 + robot_vy**2)
        
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(last_node=last_node, vx=robot_vx, vy=robot_vy, w=robot_w, dt=dt)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + dt,
            x=x, y=y, yaw=yaw, vx=robot_vx, vy=robot_vy, w=robot_w, motion_mode="crab", parent_idx=last_node_idx)
        
        return new_node

    def makeDifferentialMotionNode(self, last_node_idx, from_start_node:bool) -> GeneralizedBicycleModelNode:
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]

        # make vel
        if random.uniform(0 , 1) > 0.5:
            steer_angle = math.pi/2
        else:
            steer_angle = -math.pi/2

        if from_start_node:
            front_travel_speed = random.uniform(0 , self.max_travel_speed_)
            rear_travel_speed = random.uniform(0 , self.max_travel_speed_)
        else:
            front_travel_speed = random.uniform(0 , -self.max_travel_speed_)
            rear_travel_speed = random.uniform(0 , -self.max_travel_speed_)
        
        # compute wheel info
        front_wheel = wheelInfo(travel_speed=front_travel_speed, steer_angle=steer_angle)
        rear_wheel = wheelInfo(travel_speed=rear_travel_speed, steer_angle=steer_angle)

        # compute robot vel
        robot_vx, robot_vy, robot_w = self.gbm_.computeSystemCommand(
            front_speed=front_wheel.travel_speed_,
            front_steer=front_wheel.steer_angle_,
            rear_speed=rear_wheel.travel_speed_,
            rear_steer=rear_wheel.steer_angle_
        )
        assert abs(robot_vx) < 1e-3, "Robot Vx should be zero."

        # compute time needed
        dt = self.fixed_length_ / math.sqrt(robot_vx**2 + robot_vy**2)
        
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(last_node=last_node, vx=robot_vx, vy=robot_vy, w=robot_w, dt=dt)

        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + dt,
            x=x, y=y, yaw=yaw,vx=robot_vx, vy=robot_vy, w=robot_w, motion_mode="differential", parent_idx=last_node_idx)
        
        return new_node

    def makeAckermannSteeringMotionNode(self, last_node_idx, from_start_node:bool) -> GeneralizedBicycleModelNode:
        
        if from_start_node:
            last_node = self.node_lists_from_start_[last_node_idx]
        else:
            last_node = self.node_lists_from_goal_[last_node_idx]

        # make vel
        if last_node.front_wheel_.steer_angle_ > -last_node.rear_wheel_.steer_angle_:
            steer_angle = random.uniform(last_node.front_wheel_.steer_angle_ - self.max_steer_angle_per_loop_, +last_node.rear_wheel_.steer_angle_ + self.max_steer_angle_per_loop_)
        else:
            steer_angle = random.uniform(last_node.rear_wheel_.steer_angle_ - self.max_steer_angle_per_loop_, +last_node.front_wheel_.steer_angle_ + self.max_steer_angle_per_loop_)

        # travel_speed = random.uniform(np.max([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) - 0.1,
        #                               np.min([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) + 0.1)
        
        if from_start_node:
            travel_speed = random.uniform(0, self.max_travel_speed_)
        else:
            travel_speed = random.uniform(0, -self.max_travel_speed_)
        # compute wheel info
        front_wheel = wheelInfo(travel_speed=travel_speed, steer_angle=steer_angle)
        rear_wheel = wheelInfo(travel_speed=travel_speed, steer_angle=-steer_angle)

        # compute expected pose of new_node
        robot_vx, robot_vy, robot_w = self.gbm_.computeSystemCommand(
            front_speed=front_wheel.travel_speed_,
            front_steer=front_wheel.steer_angle_,
            rear_speed=rear_wheel.travel_speed_,
            rear_steer=rear_wheel.steer_angle_
        )
        assert abs(robot_vy) < 1e-3, "Robot Vy should be zero."

        # compute time needed
        dt = self.fixed_length_ / math.sqrt(robot_vx**2 + robot_vy**2)
        
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(last_node=last_node, vx=robot_vx, vy=robot_vy, w=robot_w, dt=dt)

        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + dt,
            x=x, y=y, yaw=yaw, vx=robot_vx, vy=robot_vy, w=robot_w, motion_mode="ackermann", parent_idx=last_node_idx)

        return new_node

    def computeNextNodePose(self, last_node: GeneralizedBicycleModelNode, vx:float, vy:float, w:float, dt:float):

        if abs(w) < 1e-3:
            # crab mode
            yaw = last_node.yaw_
            x = last_node.x_ + (math.cos(yaw) * vx - math.sin(yaw) * vy)*dt
            y = last_node.y_ + (math.sin(yaw) * vx + math.cos(yaw) * vy)*dt
        else:
            # diff & ackermann mode
            icr = [-vy / w, vx / w]
            yaw = last_node.yaw_ + w * dt
            x = (math.cos(last_node.yaw_) - math.cos(yaw)) * icr[0] - (math.sin(last_node.yaw_) - math.sin(yaw)) * icr[1] + last_node.x_
            y = (math.sin(last_node.yaw_) - math.sin(yaw)) * icr[0] + (math.cos(last_node.yaw_) - math.cos(yaw)) * icr[1] + last_node.y_
        return x, y, yaw
    
    def computeNextNodePose(self, last_node: GeneralizedBicycleModelNode, vx:float, vy:float, w:float, T:float):
        "A node has 2 polynomial sets."
        pass 
        
        "First polynomial set"
        # # Split time interval
        # num_interval = 100
        # t = np.linspace(0, T, num_interval+1) 
        # dt = T / num_interval
        # x = last_node.x_
        # y = last_node.y_
        # yaw = last_node.yaw_
        # for i in range(t):
        #     vx = 
        #     vy = 
        #     w = 
        #     x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        #     y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        #     yaw = yaw + w * dt
        "Second polynomial set"
        # for i in range(t):
        #     vx = 
        #     vy = 
        #     w = 
        #     x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        #     y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        #     yaw = yaw + w * dt
        # return x, y, yaw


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
        
    def getFinalSolutionFromTwoNodeLists(self, connect_node_in_start_list:GeneralizedBicycleModelNode, connect_node_in_goal_list:GeneralizedBicycleModelNode):

        solution = []
        node_in_start_list = copy.deepcopy(connect_node_in_start_list)
        node_in_goal_list = copy.deepcopy(connect_node_in_goal_list)
        while not node_in_start_list.parent_idx_ == None:
            
            solution.append(node_in_start_list)
            node_in_start_list = self.node_lists_from_start_[node_in_start_list.parent_idx_]

        solution.append(self.start_node_)
        solution.reverse()

        for node in solution:       
            if len(self.final_trajectory_) == 0:
                self.final_trajectory_.append(node)
                continue
            node.parent_idx_ = len(self.final_trajectory_) -1
            self.final_trajectory_.append(node)

        # Here, we miss a connection node (crab + zero_radius turn)
        # implement methods here directly, cuz member functions are not compatible now.
        ""
        # crab node
        dist = math.sqrt((self.final_trajectory_[-1].x_ - node_in_goal_list.x_)**2 + (self.final_trajectory_[-1].y_ - node_in_goal_list.y_)**2)
        dt = dist / self.max_travel_speed_
        steer_angle = math.atan2(self.final_trajectory_[-1].y_ - node_in_goal_list.y_ , self.final_trajectory_[-1].x_ - node_in_goal_list.x_)
        crab_vx = self.max_travel_speed_ * math.cos(steer_angle)
        crab_vy = self.max_travel_speed_ * math.sin(steer_angle)
        crab_w = 0
        # compute wheel info
        front_wheel = wheelInfo(travel_speed=self.max_travel_speed_, steer_angle=steer_angle)
        rear_wheel = wheelInfo(travel_speed=self.max_travel_speed_, steer_angle=steer_angle)    
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=self.final_trajectory_[-1].time_stamp_ + dt,
            x=node_in_goal_list.x_, y=node_in_goal_list.y_, yaw=self.final_trajectory_[-1].yaw_,
            vx=crab_vx, vy=crab_vy, w=crab_w, motion_mode="crab", parent_idx=len(self.final_trajectory_)-1)
        self.final_trajectory_.append(new_node)
        ""
        # zero_radius turn node (Not Yet Finished)
        # wheel_info, time_stamp
        ""
        turn_vx = 0
        turn_vy = 0
        turn_w = 0
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=self.final_trajectory_[-1].time_stamp_ + dt,
            x=node_in_goal_list.x_, y=node_in_goal_list.y_, yaw=node_in_goal_list.yaw_, 
            vx=turn_vx, vy=turn_vy, w=turn_w, motion_mode="turn", parent_idx=len(self.final_trajectory_)-1)
        self.final_trajectory_.append(new_node)

        while not node_in_goal_list.parent_idx_ == None:

            node_in_goal_list.front_wheel_.travel_speed_ = -node_in_goal_list.front_wheel_.travel_speed_
            node_in_goal_list.rear_wheel_.travel_speed_ = -node_in_goal_list.rear_wheel_.travel_speed_
            front_wheel = copy.deepcopy(node_in_goal_list.front_wheel_)
            rear_wheel = copy.deepcopy(node_in_goal_list.rear_wheel_)
            x = self.node_lists_from_goal_[node_in_goal_list.parent_idx_].x_
            y = self.node_lists_from_goal_[node_in_goal_list.parent_idx_].y_
            yaw = self.node_lists_from_goal_[node_in_goal_list.parent_idx_].yaw_
            vx = self.node_lists_from_goal_[node_in_goal_list.parent_idx_].vx_
            vy = self.node_lists_from_goal_[node_in_goal_list.parent_idx_].vy_
            w = self.node_lists_from_goal_[node_in_goal_list.parent_idx_].w_

            dt = node_in_goal_list.time_stamp_ - self.node_lists_from_goal_[node_in_goal_list.parent_idx_].time_stamp_

            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=self.final_trajectory_[-1].time_stamp_ + dt,
                x=x, y=y, yaw=yaw, vx=vx, vy=vy, w=w, motion_mode=node_in_goal_list.motion_mode_, parent_idx=len(self.final_trajectory_)-1)
            self.final_trajectory_.append(new_node)
            node_in_goal_list = self.node_lists_from_goal_[node_in_goal_list.parent_idx_]

class Visualization:
    def __init__(self) -> None:
        self.fig, self.ax = plt.subplots()
        self.gbm_ = GeneralBicycleModel(0.5,0,-0.5,0)

    def plotPath(self, node_lists):

        self.plotVehicle(node_lists=node_lists)

        for to_node in node_lists:
            if to_node.parent_idx_ == None:
                continue
            from_node = node_lists[to_node.parent_idx_]

            if to_node.motion_mode_ == "crab":
                self.plotCrabMotionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "differential":
                self.plotDiffMotionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "ackermann":
                self.plotAckermannMotionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "connection":
                self.plotConnectionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "turn":
                self.plotZeroRadiusTurnPath(from_node=from_node, to_node=to_node)
            else:
                print("Plotting Error.")

    def markAnswerNodes(self, node_lists):

        for node in node_lists:
            self.ax.plot(node.x_, node.y_, "om")
        
    def plotVehicle(self, node_lists):
        
        for n in node_lists:
            x = n.x_
            y = n.y_            
            arrow_x = 0.5 * math.cos(n.yaw_)
            arrow_y = 0.5 * math.sin(n.yaw_)
            self.ax.arrow(n.x_, n.y_, arrow_x, arrow_y, width=0.1, head_width=0.25)

    def plotConnectionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        pts_x = [from_node.x_, to_node.x_]
        pts_y = [from_node.y_, to_node.y_]
        self.ax.plot(pts_x, pts_y, 'm-')

    def plotZeroRadiusTurnPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        pts_x = [from_node.x_, to_node.x_]
        pts_y = [from_node.y_, to_node.y_]
        self.ax.plot(pts_x, pts_y, 'yo')

    def plotCrabMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        pts_x = [from_node.x_, to_node.x_]
        pts_y = [from_node.y_, to_node.y_]
        self.ax.plot(pts_x, pts_y, 'g-')

    def plotDiffMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        
        pts_x, pts_y = [], []

        vx, vy, w = self.gbm_.computeSystemCommand(
            front_speed=to_node.front_wheel_.travel_speed_,
            front_steer=to_node.front_wheel_.steer_angle_,
            rear_speed=to_node.rear_wheel_.travel_speed_,
            rear_steer=to_node.rear_wheel_.steer_angle_
        )

        for i in range(10):

            icr = [-vy / w, vx / w]
            yaw = from_node.yaw_ + (to_node.yaw_ - from_node.yaw_) / 10 * i
            x = (math.cos(from_node.yaw_) - math.cos(yaw)) * icr[0] - (math.sin(from_node.yaw_) - math.sin(yaw)) * icr[1] + from_node.x_
            y = (math.sin(from_node.yaw_) - math.sin(yaw)) * icr[0] + (math.cos(from_node.yaw_) - math.cos(yaw)) * icr[1] + from_node.y_
            pts_x.append(x)
            pts_y.append(y)

        pts_x.append(to_node.x_)
        pts_y.append(to_node.y_)

        self.ax.plot(pts_x, pts_y, 'r-')

    def plotAckermannMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        
        pts_x, pts_y = [], []

        vx, vy, w = self.gbm_.computeSystemCommand(
            front_speed=to_node.front_wheel_.travel_speed_,
            front_steer=to_node.front_wheel_.steer_angle_,
            rear_speed=to_node.rear_wheel_.travel_speed_,
            rear_steer=to_node.rear_wheel_.steer_angle_
        )

        for i in range(10):

            icr = [-vy / w, vx / w]
            yaw = from_node.yaw_ + (to_node.yaw_ - from_node.yaw_) / 10 * i
            x = (math.cos(from_node.yaw_) - math.cos(yaw)) * icr[0] - (math.sin(from_node.yaw_) - math.sin(yaw)) * icr[1] + from_node.x_
            y = (math.sin(from_node.yaw_) - math.sin(yaw)) * icr[0] + (math.cos(from_node.yaw_) - math.cos(yaw)) * icr[1] + from_node.y_
            pts_x.append(x)
            pts_y.append(y)

        pts_x.append(to_node.x_)
        pts_y.append(to_node.y_)

        self.ax.plot(pts_x, pts_y, 'b-')

    def vizOn(self):
        plt.show()

    def vizOff(self):
        plt.close()

    def plotStartAndGoalPoints(self, start_node: GeneralizedBicycleModelNode, goal_node:GeneralizedBicycleModelNode):
        
        self.ax.plot(start_node.x_, start_node.y_, "og")
        self.ax.plot(goal_node.x_, goal_node.y_, "or")

    def plotObstacles(self, obstacles):
        for obs in obstacles:
            circle = plt.Circle((obs.x_, obs.y_), obs.radius_, color='k')
            self.ax.add_patch(circle)

class Writer:
    def __init__(self) -> None:
        pass

    def saveTrajectoryAsCSV(self, trajectory):
        # 開啟輸出的 CSV 檔案
        with open('output.csv', 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['X', 'Y', 'YAW', 'VX', 'VY', 'W', 'FrontWheel_SteerAngle', 'FrontWheel_TravelSpeed', 'RearWheel_SteerAngle', 'RearWheel_TravelSpeed', 'TimeStamp', 'Motion_Mode'])

            for node in trajectory:
                writer.writerow([ 
                    node.x_, 
                    node.y_,
                    node.yaw_,
                    node.vx_, 
                    node.vy_,
                    node.w_,
                    node.front_wheel_.steer_angle_,
                    node.front_wheel_.travel_speed_,
                    node.rear_wheel_.steer_angle_,
                    node.rear_wheel_.travel_speed_,
                    node.time_stamp_,
                    node.motion_mode_
                    ])
            
def makeStartNode() -> GeneralizedBicycleModelNode:
    
    front_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    rear_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    time_stamp = 0
    x, y, yaw = 0, 0, 0
    vx, vy, w = 0, 0, 0

    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, vx=vx, vy=vy, w=w, motion_mode="None", parent_idx=None)

def makeGoalNode() -> GeneralizedBicycleModelNode:
    
    front_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    rear_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    time_stamp = 0
    x, y, yaw = 20, 20, 0
    vx, vy, w = 0, 0, 0

    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, vx=vx, vy=vy, w=w,  motion_mode="None", parent_idx=None)

def makeObstacles():
    
    obstacles = []

    obs1 = Obstacle(10, 10, 5, 3)
    obs2 = Obstacle(30, 10, 5, 3)
    obs3 = Obstacle(15, 40, 5, 3)
    obs4 = Obstacle(50, 7, 5, 3)

    obstacles.append(obs1)
    obstacles.append(obs2)
    obstacles.append(obs3)
    obstacles.append(obs4)

    return obstacles

if __name__ == '__main__' :

    p = Planner()
    viz = Visualization()
    w = Writer()

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    obstacles = makeObstacles()
    
    # for obs in obstacles:
    #     p.addObstacles(obs=obs)
    node_lists_from_start, node_lists_from_goal = p.makePlan(start_node=start_node, goal_node=goal_node)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
    # viz.plotPath(node_lists=node_lists_from_start)
    # viz.plotPath(node_lists=node_lists_from_goal)
    viz.plotPath(node_lists=p.final_trajectory_)
    # viz.markAnswerNodes(node_lists=p.final_trajectory_)
    viz.plotObstacles(obstacles=obstacles)

    # for idx in range(len(node_lists) -1):
    #     viz.plotCrabMotionPath(from_node=node_lists[idx], to_node=node_lists[idx+1])

    viz.vizOn()
    w.saveTrajectoryAsCSV(trajectory=p.final_trajectory_)

