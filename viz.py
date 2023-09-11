import matplotlib.pyplot as plt
import math
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode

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