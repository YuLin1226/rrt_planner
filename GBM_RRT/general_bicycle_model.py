#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import math
import numpy as np
from generate_random_polynomial import Polynomial

class GeneralBicycleModel:

    def __init__(self, front_wheel_x:float, front_wheel_y:float, rear_wheel_x:float, rear_wheel_y:float) -> None:
        
        # self.front_wheel_x_ = 0
        # self.front_wheel_y_ = 0
        # self.rear_wheel_x_ = 0
        # self.rear_wheel_y_ = 0

        self.gbm_matrix = np.array([
            [1, 0, -front_wheel_y],
            [0, 1, front_wheel_x],
            [1, 0, -rear_wheel_y],
            [0, 1, rear_wheel_x]
        ])


    def computeWheelCommand(self, system_vx, system_vy, system_w):

        # front_wheel_vx = system_vx - system_w * self.front_wheel_y_
        # front_wheel_vy = system_vy + system_w * self.front_wheel_x_
        # rear_wheel_vx = system_vx - system_w * self.rear_wheel_y_
        # rear_wheel_vy = system_vy + system_w * self.rear_wheel_x_

        # front_wheel_travel_speed = math.sqrt(front_wheel_vx**2 + front_wheel_vy**2)
        # front_wheel_steer_angle = math.atan2(front_wheel_vy, front_wheel_vx)
        # rear_wheel_travel_speed = math.sqrt(rear_wheel_vx**2 + rear_wheel_vy**2)
        # rear_wheel_steer_angle = math.atan2(rear_wheel_vy, rear_wheel_vx)

        vel = np.dot(self.gbm_matrix, np.array([[system_vx],[system_vy],[system_w]]))
        front_wheel_travel_speed = math.sqrt(vel[0]**2 + vel[1]**2)
        front_wheel_steer_angle = math.atan2(vel[1], vel[0])
        rear_wheel_travel_speed = math.sqrt(vel[2]**2 + vel[3]**2)
        rear_wheel_steer_angle = math.atan2(vel[3], vel[2])

        return front_wheel_travel_speed, front_wheel_steer_angle, rear_wheel_travel_speed, rear_wheel_steer_angle
    
    def computeSystemCommand(self, front_speed:float, front_steer:float, rear_speed:float, rear_steer:float):
        
        front_wheel_vx = front_speed * math.cos(front_steer)
        front_wheel_vy = front_speed * math.sin(front_steer)
        rear_wheel_vx = rear_speed * math.cos(rear_steer)
        rear_wheel_vy = rear_speed * math.sin(rear_steer)

        vel = np.dot(np.dot(np.linalg.inv(np.dot(self.gbm_matrix.T, self.gbm_matrix)), self.gbm_matrix.T), 
                     np.array([[front_wheel_vx],[front_wheel_vy],[rear_wheel_vx],[rear_wheel_vy]]))
        
        system_vx, system_vy, system_w = float(vel[0]), float(vel[1]), float(vel[2])
        return system_vx, system_vy, system_w

class wheelInfo:
    def __init__(self, travel_polynomials, steer_polynomials) -> None:
        # 2 poly for each.
        self.travel_polynomials_ = travel_polynomials
        self.steer_polynomials_ = steer_polynomials

class GeneralizedBicycleModelNode:
    def __init__(self, 
                 front_wheel:wheelInfo, 
                 rear_wheel:wheelInfo, 
                 time_stamp:int, 
                 x:float, y:float, yaw:float,
                 motion_mode:str,
                 parent_idx) -> None:
        self.front_wheel_ = front_wheel
        self.rear_wheel_ = rear_wheel
        self.time_stamp_ = time_stamp
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.motion_mode_ = motion_mode
        self.parent_idx_ = parent_idx
