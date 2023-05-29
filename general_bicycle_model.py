#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import math

class GeneralBicycleModel:

    def __init__(self, front_wheel_x:float, front_wheel_y:float, rear_wheel_x:float, rear_wheel_y:float) -> None:
        
        self.front_wheel_x_ = 0
        self.front_wheel_y_ = 0
        self.rear_wheel_x_ = 0
        self.rear_wheel_y_ = 0

    def computeWheelCommand(self, system_vx, system_vy, system_w):

        front_wheel_vx = system_vx - system_w * self.front_wheel_y_
        front_wheel_vy = system_vy + system_w * self.front_wheel_x_
        rear_wheel_vx = system_vx - system_w * self.rear_wheel_y_
        rear_wheel_vy = system_vy + system_w * self.rear_wheel_x_

        front_wheel_travel_speed = math.sqrt(front_wheel_vx**2 + front_wheel_vy**2)
        front_wheel_steer_angle = math.atan2(front_wheel_vy, front_wheel_vx)
        rear_wheel_travel_speed = math.sqrt(rear_wheel_vx**2 + rear_wheel_vy**2)
        rear_wheel_steer_angle = math.atan2(rear_wheel_vy, rear_wheel_vx)

        return front_wheel_travel_speed, front_wheel_steer_angle, rear_wheel_travel_speed, rear_wheel_steer_angle