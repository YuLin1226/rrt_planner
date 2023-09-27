import matplotlib.pyplot as plt
import math
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode
import numpy as np

class Visualization:


    def __init__(self, car_size=[1.5, 0.6]) -> None:
        
        self.length_ = car_size[0]
        self.width_ = car_size[1]
        self.fig, self.ax = plt.subplots()
        self.gbm_ = GeneralBicycleModel(0.5,0,-0.5,0)
        self.T_ = 5
        self.num_interval_ = 100
        self.wheel_base_ = 1
        self.show_car_ = True

    def plotCar(self, x, y, yaw, truckcolor="-k"): 
    
        outline = np.array([[-self.length_/2, self.length_/2, self.length_/2, -self.length_/2, -self.length_/2],
                            [self.width_ / 2, self.width_ / 2, - self.width_ / 2, -self.width_ / 2, self.width_ / 2]])

        Rot1 = np.array([[math.cos(yaw), math.sin(yaw)],
                        [-math.sin(yaw), math.cos(yaw)]])

        outline = (outline.T.dot(Rot1)).T
        outline[0, :] += x
        outline[1, :] += y

        plt.plot(np.array(outline[0, :]).flatten(),
                np.array(outline[1, :]).flatten(), truckcolor)
        
    def plotPath(self, node_lists):

        # self.plotVehicle(node_lists=node_lists)

        for to_node in node_lists:
            if to_node.parent_idx_ == None:
                continue
            from_node = node_lists[to_node.parent_idx_]

            if to_node.motion_mode_ == "crab":
                self.plotCrabMotionPath(from_node=from_node, to_node=to_node)
            elif to_node.motion_mode_ == "crab/differential":
                self.plotSwitchMotionPath(from_node=from_node, to_node=to_node, switch_type=to_node.motion_mode_)
            elif to_node.motion_mode_ == "crab/ackermann":
                self.plotSwitchMotionPath(from_node=from_node, to_node=to_node, switch_type=to_node.motion_mode_)
            elif to_node.motion_mode_ == "differential/crab":
                self.plotSwitchMotionPath(from_node=from_node, to_node=to_node, switch_type=to_node.motion_mode_)
            elif to_node.motion_mode_ == "ackermann/crab":
                self.plotSwitchMotionPath(from_node=from_node, to_node=to_node, switch_type=to_node.motion_mode_)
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
        
        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        xs = [x]
        ys = [y]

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
                if self.show_car_:
                    self.plotCar(x, y, yaw)
        
        self.ax.plot(xs, ys, 'g-')

    def plotDiffMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):

        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        xs = [x]
        ys = [y]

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
                if self.show_car_:
                    self.plotCar(x, y, yaw)
        
        self.ax.plot(xs, ys, 'r-')

    def plotAckermannMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        
        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        xs = [x]
        ys = [y]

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
                if self.show_car_:
                    self.plotCar(x, y, yaw)
        
        self.ax.plot(xs, ys, 'b-')

    def plotSwitchMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode, switch_type:str):
        
        line_style = 'solid'
        if switch_type == "crab/ackermann":
            viz_type = 'c'
        
        if switch_type == "crab/differential":
            viz_type = 'y'
        
        if switch_type == "ackermann/crab":
            viz_type = 'm'
        
        if switch_type == "differential/crab":
            viz_type = 'orange'
        

        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        xs = [x]
        ys = [y]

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
                if self.show_car_:
                    self.plotCar(x, y, yaw)
        
        self.ax.plot(xs, ys, linestyle = line_style, color=viz_type)

    def vizOn(self):
        plt.show()

    def vizOff(self):
        plt.close()

    def plotStartAndGoalPoints(self, start_node: GeneralizedBicycleModelNode, goal_node:GeneralizedBicycleModelNode):
        
        self.ax.plot(start_node.x_, start_node.y_, "og")
        goal_circle = plt.Circle((goal_node.x_, goal_node.y_), 2.5, fill=True, color="red")
        self.ax.add_patch(goal_circle)

    def plotObstacles(self, obstacles):
        for obs in obstacles:
            circle = plt.Circle((obs.x_, obs.y_), obs.radius_, color='k')
            self.ax.add_patch(circle)