import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import math
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode
import numpy as np
from map_server import MapServer

class Visualization:
    def __init__(self) -> None:
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.gbm_ = GeneralBicycleModel(0.5,0,-0.5,0)
        self.T_ = 5
        self.num_interval_ = 100
        self.wheel_base_ = 0.8
        self.show_on_map_ = False
        self.map_server_ = None
        self.pause_period_ = 1

    def addMapServer(self, map_server:MapServer):
        self.map_server_ = map_server
        self.show_on_map_ = True
    
    def plotMap(self):
        if self.show_on_map_:
            self.ax.imshow(self.map_server_.map_, cmap='gray', origin='lower', vmin=0, vmax=255)            
            y_bound, x_bound = np.shape(self.map_server_.map_)
            self.ax.set_xlim(0, x_bound)
            self.ax.set_ylim(0, y_bound)
            self.ax.set_xlabel("X")
            self.ax.set_ylabel("Y")
            self.ax.set_title(f"Unit: {self.map_server_.res_} m")

    def plotPath(self, node_lists):

        for to_node in node_lists:
            if to_node.parent_idx_ is None or to_node.parent_idx_ == -1:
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
            x, y = self.pointsToShowOnMapOperation(node.x_, node.y_)
            self.ax.plot(x, y, "om")
        
    def plotVehicle(self, node_lists, length=1.5, width=0.6, color='Magenta'):
        
        def getInterpolatedPoses(from_node, to_node, interpolation_interval=5):
            x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
            half_T = self.T_ / 2
            ts = np.linspace(0, half_T, self.num_interval_) 
            dt = np.average(np.diff(ts))
            xs = [x]
            ys = [y]
            yaws = [yaw]
            
            for i in range(2):
                count = 0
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
                    # interpolation_interval is used to store data into lists every _ times.
                    if (count % interpolation_interval) == 0:
                        xs.append(x)
                        ys.append(y)
                        yaws.append(yaw)
                    count = count + 1
            return xs, ys, yaws

        def getVehiclePolygon(x, y, yaw, length=1.5, width=0.6):
            
            x1 = (length / 2)*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
            y1 = (length / 2)*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
            x2 = ((-1)*(length / 2))*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
            y2 = ((-1)*(length / 2))*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
            x3 = ((-1)*(length / 2))*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
            y3 = ((-1)*(length / 2))*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
            x4 = (length / 2)*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
            y4 = (length / 2)*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
            x1, y1 = self.pointsToShowOnMapOperation(x1, y1)
            x2, y2 = self.pointsToShowOnMapOperation(x2, y2)
            x3, y3 = self.pointsToShowOnMapOperation(x3, y3)
            x4, y4 = self.pointsToShowOnMapOperation(x4, y4)
            polygon = patches.Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], closed=True, edgecolor=color, facecolor=(1, 1, 1, 0))
            return polygon

        for to_node in node_lists:
            if to_node.parent_idx_ is None or to_node.parent_idx_ == -1:
                continue
            from_node = node_lists[to_node.parent_idx_]
            xs, ys, yaws = getInterpolatedPoses(from_node=from_node, to_node=to_node)
            for x, y, yaw in zip(xs, ys, yaws):
                polygon = getVehiclePolygon(x=x, y=y, yaw=yaw, length=length, width=width)
                self.ax.add_patch(polygon)

    def plotConnectionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        from_x, from_y = self.pointsToShowOnMapOperation(from_node.x_, from_node.y_)
        to_x, to_y = self.pointsToShowOnMapOperation(to_node.x_, to_node.y_)
        pts_x = [from_x, to_x]
        pts_y = [from_y, to_y]
        self.ax.plot(pts_x, pts_y, 'm-')

    def plotZeroRadiusTurnPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        from_x, from_y = self.pointsToShowOnMapOperation(from_node.x_, from_node.y_)
        to_x, to_y = self.pointsToShowOnMapOperation(to_node.x_, to_node.y_)
        pts_x = [from_x, to_x]
        pts_y = [from_y, to_y]
        self.ax.plot(pts_x, pts_y, 'yo')

    def plotCrabMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        
        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
        xs = [pt_x]
        ys = [pt_y]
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
                pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
                xs.append(pt_x)
                ys.append(pt_y)
        
        self.ax.plot(xs, ys, 'g-')

    def plotDiffMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):

        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
        xs = [pt_x]
        ys = [pt_y]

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
                pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
                xs.append(pt_x)
                ys.append(pt_y)
        
        self.ax.plot(xs, ys, 'r-')

    def plotAckermannMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode):
        
        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
        xs = [pt_x]
        ys = [pt_y]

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
                pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
                xs.append(pt_x)
                ys.append(pt_y)
        
        self.ax.plot(xs, ys, 'b-')

    def plotSwitchMotionPath(self, from_node: GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode, switch_type:str):
        
        line_style = 'solid'
        if switch_type == "crab/ackermann":
            viz_type = 'lightskyblue'
        
        if switch_type == "crab/differential":
            viz_type = 'lightcoral'
        
        if switch_type == "ackermann/crab":
            viz_type = 'lightskyblue'
        
        if switch_type == "differential/crab":
            viz_type = 'lightcoral'
        

        x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
        half_T = self.T_ / 2
        ts = np.linspace(0, half_T, self.num_interval_) 
        dt = np.average(np.diff(ts))
        pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
        xs = [pt_x]
        ys = [pt_y]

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
                pt_x, pt_y = self.pointsToShowOnMapOperation(x, y)
                xs.append(pt_x)
                ys.append(pt_y)
        
        self.ax.plot(xs, ys, linestyle = line_style, color=viz_type)

    def vizOn(self):
        if self.show_on_map_:
            self.ax.set_xlim(xmin=0, xmax=np.shape(self.map_server_.map_)[1])
            self.ax.set_ylim(ymin=0, ymax=np.shape(self.map_server_.map_)[0])
        
        labels = ['Path by Crab Mode', 
                  'Path by Tangential Mode', 
                  'Path by Differential Drive Mode',
                  'Path by Crab/Differential Drive Mode',
                  'Path by Crab/Tangential Mode',
                  'Path by Differential Drive/Tangential Mode',]
        # labels = ['GBM Robot Poses', 'Path by Crab Mode', 'Path by Tangential Mode', 'Path by Differential Drive Mode']

        # Adding legend with custom labels and colors
        legend_labels = [
            # Line2D([0], [0], marker='o', color='w', markerfacecolor='Magenta', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='lightcoral', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='lightskyblue', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='lightpink', markersize=10),
        ]

        self.ax.legend(legend_labels, labels, loc='lower right')

        plt.show()

    def vizOff(self):
        plt.close()

    def plotStartAndGoalPoints(self, start_node: GeneralizedBicycleModelNode, goal_node:GeneralizedBicycleModelNode):
        
        start_x, start_y = self.pointsToShowOnMapOperation(start_node.x_, start_node.y_)
        goal_x, goal_y = self.pointsToShowOnMapOperation(goal_node.x_, goal_node.y_)
        # Plot start node as a circle
        start_circle_size = 1 if not self.show_on_map_ else 10
        start_circle = plt.Circle((start_x, start_y), start_circle_size, fill=True, color="grey")
        self.ax.add_patch(start_circle)
        # Plot goal node as a circle
        goal_circle_size = 2.5 if not self.show_on_map_ else 100
        goal_circle = plt.Circle((goal_x, goal_y), goal_circle_size, fill=True, color="orange")
        self.ax.add_patch(goal_circle)

    def pointsToShowOnMapOperation(self, x, y):
        if self.show_on_map_:
            x, y = self.map_server_.transformPositionToMapGrid(x, y)
        return x, y
    
    def showAnimation(self, sample, candidates, node_lists, start_node, goal_node):

        def plotCandidates(candidates, node_lists):
            
            for to_node in candidates:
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

        self.ax.cla()
        if self.show_on_map_:
            self.plotMap()
        else:
            self.ax.set_xlim(start_node.x_ - 10, goal_node.x_ + 10)
            self.ax.set_ylim(start_node.y_ - 10, goal_node.y_ + 10)
        sample_x , sample_y = self.pointsToShowOnMapOperation(x=sample[0], y=sample[1])
        self.ax.plot(sample_x, sample_y, 'mo')
        plotCandidates(candidates=candidates, node_lists=node_lists)
        self.plotPath(node_lists=node_lists)
        self.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
        best_node_x, best_node_y = self.pointsToShowOnMapOperation(x=node_lists[-1].x_, y=node_lists[-1].y_)
        self.ax.plot(best_node_x, best_node_y, 'ro')
        plt.pause(self.pause_period_)

    def vizVehicleAnimation(self, start_node, goal_node, node_lists, length=1.0, width=0.6, color='Magenta'):
        
        def getInterpolatedPoses(from_node, to_node, interpolation_interval=5):
            x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
            half_T = self.T_ / 2
            ts = np.linspace(0, half_T, self.num_interval_) 
            dt = np.average(np.diff(ts))
            xs = [x]
            ys = [y]
            yaws = [yaw]

            
            front_steer = to_node.front_wheel_.steer_polynomials_[0].c_
            rear_steer = to_node.rear_wheel_.steer_polynomials_[0].c_
            f_steers = [front_steer]
            r_steers = [rear_steer]
            
            for i in range(2):
                count = 0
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
                    # interpolation_interval is used to store data into lists every _ times.
                    if (count % interpolation_interval) == 0:
                        xs.append(x)
                        ys.append(y)
                        yaws.append(yaw)
                        f_steers.append(front_steer)
                        r_steers.append(rear_steer)
                    count = count + 1
            return xs, ys, yaws, f_steers, r_steers

        def getVehiclePolygon(x, y, yaw, length=1.5, width=0.6):
            
            x1 = (length / 2)*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
            y1 = (length / 2)*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
            x2 = ((-1)*(length / 2))*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
            y2 = ((-1)*(length / 2))*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
            x3 = ((-1)*(length / 2))*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
            y3 = ((-1)*(length / 2))*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
            x4 = (length / 2)*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
            y4 = (length / 2)*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
            x1, y1 = self.pointsToShowOnMapOperation(x1, y1)
            x2, y2 = self.pointsToShowOnMapOperation(x2, y2)
            x3, y3 = self.pointsToShowOnMapOperation(x3, y3)
            x4, y4 = self.pointsToShowOnMapOperation(x4, y4)
            polygon = patches.Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], closed=True, edgecolor=color, facecolor=(1, 1, 1, 0))
            return polygon

        def getWheelPolygon(x, y, yaw, steer, wheel_base, if_reverse=False, wheel_length=0.3, wheel_width=0.1):
            if not if_reverse:
                center_x = wheel_base / 2 * math.cos(yaw) + x
                center_y = wheel_base / 2 * math.sin(yaw) + y
            else:
                center_x = -wheel_base / 2 * math.cos(yaw) + x
                center_y = -wheel_base / 2 * math.sin(yaw) + y

            steer = steer + yaw

            x1 = (wheel_length / 2)*math.cos(steer) - (wheel_width / 2)*math.sin(steer) + center_x
            y1 = (wheel_length / 2)*math.sin(steer) + (wheel_width / 2)*math.cos(steer) + center_y
            x2 = ((-1)*(wheel_length / 2))*math.cos(steer) - (wheel_width / 2)*math.sin(steer) + center_x
            y2 = ((-1)*(wheel_length / 2))*math.sin(steer) + (wheel_width / 2)*math.cos(steer) + center_y
            x3 = ((-1)*(wheel_length / 2))*math.cos(steer) - ((-1)*(wheel_width / 2))*math.sin(steer) + center_x
            y3 = ((-1)*(wheel_length / 2))*math.sin(steer) + ((-1)*(wheel_width / 2))*math.cos(steer) + center_y
            x4 = (wheel_length / 2)*math.cos(steer) - ((-1)*(wheel_width / 2))*math.sin(steer) + center_x
            y4 = (wheel_length / 2)*math.sin(steer) + ((-1)*(wheel_width / 2))*math.cos(steer) + center_y
            x1, y1 = self.pointsToShowOnMapOperation(x1, y1)
            x2, y2 = self.pointsToShowOnMapOperation(x2, y2)
            x3, y3 = self.pointsToShowOnMapOperation(x3, y3)
            x4, y4 = self.pointsToShowOnMapOperation(x4, y4)
            polygon = patches.Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], closed=True, edgecolor='saddlebrown', facecolor=(1, 1, 1, 0))
            return polygon

        self.ax.cla()
        self.plotMap()
        self.plotPath(node_lists=node_lists)
        self.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
        plt.pause(self.pause_period_)

        for to_node in node_lists:
            if to_node.parent_idx_ is None or to_node.parent_idx_ == -1:
                continue
            from_node = node_lists[to_node.parent_idx_]
            xs, ys, yaws, front_steers, rear_steers = getInterpolatedPoses(from_node=from_node, to_node=to_node)
            for x, y, yaw, front_steer, rear_steer in zip(xs, ys, yaws, front_steers, rear_steers):
                
                self.ax.cla()
                self.plotMap()
                self.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
                self.plotPath(node_lists=node_lists)
                polygon = getVehiclePolygon(x=x, y=y, yaw=yaw, length=length, width=width)
                self.ax.add_patch(polygon)
                front_wheel_polygon = getWheelPolygon(x=x, y=y, yaw=yaw, steer=front_steer, if_reverse=False, wheel_base=self.wheel_base_)
                self.ax.add_patch(front_wheel_polygon)
                rear_wheel_polygon = getWheelPolygon(x=x, y=y, yaw=yaw, steer=rear_steer, if_reverse=True, wheel_base=self.wheel_base_)
                self.ax.add_patch(rear_wheel_polygon)
                plt.pause(self.pause_period_)
