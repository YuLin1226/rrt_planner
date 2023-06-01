#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import random
import math
import copy
import time
import matplotlib.pyplot as plt
import numpy as np
from general_bicycle_model import GeneralBicycleModel

class wheelInfo:
    def __init__(self, travel_speed, steer_angle) -> None:
        self.travel_speed_ = travel_speed
        self.steer_angle_ = steer_angle

class GeneralizedBicycleModelNode:
    def __init__(self, 
                 front_wheel:wheelInfo, 
                 rear_wheel:wheelInfo, 
                 time_stamp:int, 
                 x:float, y:float, yaw:float, 
                 motion_mode:str) -> None:
        self.front_wheel_ = front_wheel
        self.rear_wheel_ = rear_wheel
        self.time_stamp_ = time_stamp
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.motion_mode_ = motion_mode

class Planner:
    def __init__(self) -> None:
        self.node_lists_ = []
        self.start_node_ = None
        self.goal_node_ = None
        self.fixed_length_ = 1
        self.gbm_ = GeneralBicycleModel(0.5, 0, -0.5, 0)
        self.max_travel_speed_ = 0.5
        self.max_steer_angle_per_loop_ = math.pi / 180 * 20


    def makePlan(self, start_node:GeneralizedBicycleModelNode, goal_node: GeneralizedBicycleModelNode):
        self.start_node_ = start_node
        self.goal_node_ = goal_node
        # add start node to lists
        self.node_lists_.append(self.start_node_)

        for i in range(10):
            self.sample()

        return self.node_lists_

    def sample(self):

        last_node = self.node_lists_[-1]

        mode_select = random.uniform(0.35, 0.66)
        if mode_select < 0.33:
            new_node = self.makeCrabMotionNode(last_node=last_node)
        elif mode_select >= 0.33 and mode_select < 0.66:
            new_node = self.makeDifferentialMotionNode(last_node=last_node)
        else:
            new_node = self.makeAckermannSteeringMotionNode(last_node=last_node)
        self.node_lists_.append(new_node)

    def nodeExpand(self):
        pass

    def makeCrabMotionNode(self, last_node:GeneralizedBicycleModelNode) -> GeneralizedBicycleModelNode:
        
        # make vel
        steer_angle = random.uniform(np.max([last_node.front_wheel_.steer_angle_, last_node.rear_wheel_.steer_angle_]) - self.max_steer_angle_per_loop_,
                                     np.min([last_node.front_wheel_.steer_angle_, last_node.rear_wheel_.steer_angle_]) + self.max_steer_angle_per_loop_)
        # travel_speed = random.uniform(np.max([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) - 0.1,
        #                               np.min([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) + 0.1)
        
        travel_speed = random.uniform(0, self.max_travel_speed_)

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
        assert robot_w < 1e-3, "Robot W should be zero."
        
        # compute time needed
        dt = self.fixed_length_ / math.sqrt(robot_vx**2 + robot_vy**2)
        
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(last_node=last_node, vx=robot_vx, vy=robot_vy, w=robot_w, dt=dt)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + dt,
            x=x, y=y, yaw=yaw, motion_mode="crab")
        
        return new_node

    def makeDifferentialMotionNode(self, last_node:GeneralizedBicycleModelNode) -> GeneralizedBicycleModelNode:
        
        # make vel
        if random.uniform(0 , 1) > 0.5:
            steer_angle = math.pi/2
        else:
            steer_angle = -math.pi/2

        front_travel_speed = random.uniform(0 , self.max_travel_speed_)
        rear_travel_speed = random.uniform(0 , self.max_travel_speed_)
        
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
        assert robot_vx < 1e-3, "Robot Vx should be zero."

        # compute time needed
        dt = self.fixed_length_ / math.sqrt(robot_vx**2 + robot_vy**2)
        print(robot_vx, robot_vy, robot_w, dt)
        
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(last_node=last_node, vx=robot_vx, vy=robot_vy, w=robot_w, dt=dt)

        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + dt,
            x=x, y=y, yaw=yaw, motion_mode="differential")
        
        return new_node

    def makeAckermannSteeringMotionNode(self, last_node:GeneralizedBicycleModelNode) -> GeneralizedBicycleModelNode:
        
        # make vel
        if last_node.front_wheel_.steer_angle_ > -last_node.rear_wheel_.steer_angle_:
            steer_angle = random.uniform(last_node.front_wheel_.steer_angle_ - self.max_steer_angle_per_loop_, +last_node.rear_wheel_.steer_angle_ + self.max_steer_angle_per_loop_)
        else:
            steer_angle = random.uniform(last_node.rear_wheel_.steer_angle_ - self.max_steer_angle_per_loop_, +last_node.front_wheel_.steer_angle_ + self.max_steer_angle_per_loop_)

        # travel_speed = random.uniform(np.max([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) - 0.1,
        #                               np.min([last_node.front_wheel_.travel_speed_, last_node.rear_wheel_.travel_speed_]) + 0.1)
        
        travel_speed = random.uniform(0, self.max_travel_speed_)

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
        assert robot_vy < 1e-3, "Robot Vy should be zero."

        # compute time needed
        dt = self.fixed_length_ / math.sqrt(robot_vx**2 + robot_vy**2)
        
        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(last_node=last_node, vx=robot_vx, vy=robot_vy, w=robot_w, dt=dt)

        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + dt,
            x=x, y=y, yaw=yaw, motion_mode="ackermann")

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

class Visualization:
    def __init__(self) -> None:
        self.fig, self.ax = plt.subplots()
        self.gbm_ = GeneralBicycleModel(0.5,0,-0.5,0)

    def plotPath(self, node_lists):

        self.plotVehicle(node_lists=node_lists)

        for idx in range(len(node_lists) -1):
            from_node = node_lists[idx]
            to_node = node_lists[idx+1]

            if to_node.motion_mode_ == "crab":
                self.plotCrabMotionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "differential":
                self.plotDiffMotionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "ackermann":
                self.plotAckermannMotionPath(from_node=from_node, to_node=to_node)
            else:
                print("Plotting Error.")
        
    def plotVehicle(self, node_lists):
        
        for n in node_lists:
            x = n.x_
            y = n.y_            
            arrow_x = 0.5 * math.cos(n.yaw_)
            arrow_y = 0.5 * math.sin(n.yaw_)
            self.ax.arrow(n.x_, n.y_, arrow_x, arrow_y, width=0.1, head_width=0.25)
        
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

def makeStartNode() -> GeneralizedBicycleModelNode:
    
    front_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    rear_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    time_stamp = 0
    x, y, yaw = 0, 0, 0

    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None")

def makeGoalNode() -> GeneralizedBicycleModelNode:
    
    front_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    rear_wheel_info = wheelInfo(travel_speed=0, steer_angle=0)
    time_stamp = 0
    x, y, yaw = 10, 10, 0

    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None")

if __name__ == '__main__' :

    p = Planner()
    viz = Visualization()

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    
    node_lists = p.makePlan(start_node=start_node, goal_node=goal_node)
    viz.plotPath(node_lists=node_lists)
    # for idx in range(len(node_lists) -1):
    #     viz.plotCrabMotionPath(from_node=node_lists[idx], to_node=node_lists[idx+1])

    viz.vizOn()

