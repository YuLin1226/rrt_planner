#!/usr/bin/python3
# -*- coding: UTF-8 -*-

from general_bicycle_model import GeneralBicycleModel
import csv
import rospy
from geometry_msgs.msg import Twist

class CommandPublisher:

    def __init__(self, csv_name:str, topic_name:str) -> None:

        self.csv_name_ = csv_name
        self.node_lists_ = []
        self.gbm_ = GeneralBicycleModel(0.5, 0, -0.5, 0)
        self.first_time_pub_ = True
        self.t0_ = 0
        self.publisher_ = rospy.Publisher(topic_name, Twist, queue_size = 1)
        rospy.init_node('rrt_planned_cmd_vel_node')

        pass

    def getTimeNow(self) -> float:
        
        now = rospy.get_rostime()
        return now.to_sec()

    def publishCommand(self, twist:Twist):
        
        self.publisher_.publish(twist)
        
    def getDataFromCSV(self):
        
        with open(self.csv_name_, newline='') as csvfile:
            rows = csv.reader(csvfile)
            n = 0
            for row in rows:
                if n == 0:
                    n += 1
                    continue

                self.node_lists_.append(row)
            # Node List Info:
            # x | y | yaw | vx | vy | w | front_wheel: angle | front_wheel: speed | rear_wheel: angle | rear_wheel: speed  | time_stamp
        
    def prepareRobotCommand(self) -> Twist:
        
        if self.first_time_pub_:
            self.t0_ = self.getTimeNow()
            self.first_time_pub_ = False

        nth = 0
        for node in self.node_lists_:

            current_time = self.getTimeNow() - self.t0_
            if current_time > float(node[10]):
                nth += 1
            else:
                break

        # front_wheel_angle = float(self.node_lists_[nth][6])
        # front_wheel_speed = float(self.node_lists_[nth][7])
        # rear_wheel_angle = float(self.node_lists_[nth][8])
        # rear_wheel_speed = float(self.node_lists_[nth][9])
        # vx, vy, w = self.gbm_.computeSystemCommand(front_steer=front_wheel_angle, front_speed=front_wheel_speed, rear_steer=rear_wheel_angle, rear_speed=rear_wheel_speed)
        vx = float(self.node_lists_[nth][3])
        vy = float(self.node_lists_[nth][4])
        w = float(self.node_lists_[nth][5])

        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = vy
        twist.linear.z = 0
        twist.angular.x = 0
        twist.angular.y = 0
        twist.angular.z = w
        return twist
    
    def start(self):

        self.getDataFromCSV()

        while not rospy.is_shutdown():

            twist = self.prepareRobotCommand()
            self.publishCommand(twist)

if __name__ == '__main__' :

    CP = CommandPublisher(csv_name="output.csv", topic_name="dual_wheel_steering_controller/cmd_vel")
    CP.start()

    