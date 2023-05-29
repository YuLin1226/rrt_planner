#!/usr/bin/python3
# -*- coding: UTF-8 -*-

class GeneralBicycleModel:

    def __init__(self, front_wheel_x:float, front_wheel_y:float, rear_wheel_x:float, rear_wheel_y:float) -> None:
        
        self.front_wheel_x_ = 0
        self.front_wheel_y_ = 0
        self.rear_wheel_x_ = 0
        self.rear_wheel_y_ = 0

    def computeWheelCommand(self, system_vx, system_vy, system_w):

        front_wheel_travel_speed = system_vx - system_w * self.front_wheel_y_
        front_wheel_steer_angle = system_vy + system_w * self.front_wheel_x_
        rear_wheel_travel_speed = system_vx - system_w * self.rear_wheel_y_
        rear_wheel_steer_angle = system_vy + system_w * self.rear_wheel_x_

        return front_wheel_travel_speed, front_wheel_steer_angle, rear_wheel_travel_speed, rear_wheel_steer_angle