#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import matplotlib.pyplot as plt
import math
import copy
import numpy as np
from csv_writer import Writer
from map_server import MapServer
from bresenham import bresenham

class Node:
    def __init__(self, x, y, yaw, v, w, parent_idx) -> None:
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.v_ = v
        self.w_ = w
        self.parent_idx_ = parent_idx
        self.map_ = None

class Visualization:
    def __init__(self) -> None:
        self.fig, self.ax = plt.subplots()
        self.wheel_base_ = 1
        self.show_on_map_ = False
        self.map_server_ = None
        self.dt_ = 5

    def markAnswerNodes(self, node_lists):
        for node in node_lists:
            x, y = self.pointsToShowOnMapOperation(node.x_, node.y_)
            self.ax.plot(x, y, "om")

    def plotVehicle(self, node_lists, length=1.5, width=0.6):
        
        for n in node_lists:       
            x, y, yaw = n.x_, n.y_, n.yaw_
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
            pts_x = [x1, x2, x3, x4, x1]
            pts_y = [y1, y2, y3, y4, y1]
            self.ax.plot(pts_x, pts_y, 'm-')

    def plotMap(self, map_server:MapServer):
        self.map_server_ = map_server
        self.ax.imshow(self.map_server_.map_, cmap='gray', origin='lower', vmin=0,vmax=255)
        self.show_on_map_ = True

    def pointsToShowOnMapOperation(self, x, y):
        if self.show_on_map_:
            x, y = self.map_server_.transformPositionToMapGrid(x, y)
        return x, y

    def plotPath(self, node_lists):

        for to_node in node_lists:
            if to_node.parent_idx_ == None:
                continue
            from_node = node_lists[to_node.parent_idx_]
            self.plotMotionBetweenNodes(from_node, to_node)

    def plotMotionBetweenNodes(self, from_node: Node, to_node: Node):
        
        def getDisplacement(v, w, dt):
            if w == 0:
                dyaw = 0
                dx = v * dt
                dy = 0
            else:
                radius = v / w
                dyaw = w * dt
                dx = radius * math.sin(dyaw)
                dy = radius * (1 - math.cos(dyaw))
            return dx, dy, dyaw
        
        xs, ys = [], []
        ts = np.linspace(0, self.dt_, 10) 
        for t in ts:
            dx, dy, _ = getDisplacement(to_node.v_, to_node.w_, t)
            x = from_node.x_ + (dx * math.cos(from_node.yaw_) - dy * math.sin(from_node.yaw_))
            y = from_node.y_ + (dx * math.sin(from_node.yaw_) + dy * math.cos(from_node.yaw_))
            x, y = self.pointsToShowOnMapOperation(x, y)
            xs.append(x)
            ys.append(y)

        self.ax.plot(xs, ys, 'g-')

    def vizOn(self):
        if self.show_on_map_:
            self.ax.set_xlim(xmin=0, xmax=np.shape(self.map_server_.map_)[1])
            self.ax.set_ylim(ymin=0, ymax=np.shape(self.map_server_.map_)[0])
        plt.show()

    def plotStartAndGoalPoints(self, start_node:Node, goal_node:Node):
        
        start_x, start_y = self.pointsToShowOnMapOperation(start_node.x_, start_node.y_)
        goal_x, goal_y = self.pointsToShowOnMapOperation(goal_node.x_, goal_node.y_)
        circle_size = 2.5 if not self.show_on_map_ else 100
        self.ax.plot(start_x, start_y, "og")
        goal_circle = plt.Circle((goal_x, goal_y), circle_size, fill=True, color="red")
        self.ax.add_patch(goal_circle)

class Planner:

    def __init__(self) -> None:
        self.node_lists_from_start_ = []
        self.goal_reached_ = False
        self.final_trajectory_ = None
        self.search_area_ = [[0,30], [0,30]]
        self.linear_v_max_ = 0.47
        self.angular_v_max_ = np.deg2rad(30)
        self.start_node_ = None
        self.goal_node_ = None
        self.iteration_nums_ = 3000
        self.tolerance_ = 1
        self.dt_ = 5

    def makePlan(self, start_node, goal_node):
        self.start_node_ = start_node
        self.goal_node_ = goal_node
        self.node_lists_from_start_.append(self.start_node_)

        for i in range(self.iteration_nums_):

            # from start
            # Step 1 : sample
            sample = self.sample()
            # Step 2 : find nearest node
            nearest_node_idx = self.findNearestNodeIndex(sample=sample)
            # Step 3 : node expansion
            self.nodeExpand(nearest_node_idx=nearest_node_idx)

            if self.checkGoalReached():
                print("Goal Reached.")
                self.goal_reached_ = True
                self.final_trajectory_ = self.getFinalSolutionFromStartNodeLists(self.node_lists_from_start_[-1])
                break

        return self.node_lists_from_start_
    
    def sample(self):
        
        # 0.3 should be an user-defined param
        if random.randint(0, 100) > 30:
            sample = [  random.uniform(self.search_area_[0][0], self.search_area_[0][1]),
                        random.uniform(self.search_area_[1][0], self.search_area_[1][1])    ]
        else:
            sample = [self.goal_node_.x_, self.goal_node_.y_]
        
        return sample
    
    def findNearestNodeIndex(self, sample):

        dist_list = [(node.x_ - sample[0]) ** 2 + (node.y_ - sample[1]) ** 2
                for node in self.node_lists_from_start_]
        idx = dist_list.index(min(dist_list))
        return idx
    
    def nodeExpand(self, nearest_node_idx):
        
        def getDisplacement(v, w, dt):
            if w == 0:
                dyaw = 0
                dx = v * dt
                dy = 0
            else:
                radius = v / w
                dyaw = w * dt
                dx = radius * math.sin(dyaw)
                dy = radius * (1 - math.cos(dyaw))
            return dx, dy, dyaw
            
        def getPathCost(nearest_node, tmp_node, m1=1, m2=0):
            dist = (nearest_node.x_ - tmp_node.x_)**2 + (nearest_node.y_ - tmp_node.y_)**2
            dist_cost = m1 * math.sqrt(dist)
            angle = abs(tmp_node.yaw_ - nearest_node.yaw_)
            angle_cost = m2 * angle
            return dist_cost + angle_cost

        cost = None
        new_node = None
        nearest_node = self.node_lists_from_start_[nearest_node_idx]

        # 如果真的照作者的candidate去寫的話
        # 因為每一次候選都是固定值的，然後Cost又和nearest相減，這樣會直接消除全域性
        # 導致會出現繞圈圈的節點擴展特性
        v_range = random.uniform(0, self.linear_v_max_)
        w_range = random.uniform(0, self.angular_v_max_)

        v_candidate = np.linspace(0, v_range, 10) 
        w_candidate = np.linspace(-w_range, w_range, 21) 

        for v in v_candidate:
            if v == 0:
                continue
            for w in w_candidate:
                dx, dy, dyaw = getDisplacement(v, w, self.dt_)
                x_tmp = nearest_node.x_ + (dx * math.cos(nearest_node.yaw_) - dy * math.sin(nearest_node.yaw_))
                y_tmp = nearest_node.y_ + (dx * math.sin(nearest_node.yaw_) + dy * math.cos(nearest_node.yaw_))
                yaw_tmp = math.atan2(math.sin(nearest_node.yaw_ + dyaw), math.cos(nearest_node.yaw_ + dyaw))
                tmp_node = Node(x=x_tmp, y=y_tmp, yaw=yaw_tmp, v=v, w=w, parent_idx=nearest_node_idx)
                tmp_cost = getPathCost(nearest_node, tmp_node)
                
                # Need to add obstacle check here.
                if self.checkNodeCollision(tmp_node):
                    continue

                if cost is None:
                    cost = tmp_cost
                    new_node = tmp_node
                    continue
                if tmp_cost < cost:
                    cost = tmp_cost
                    new_node = tmp_node

        if new_node is not None:
            self.node_lists_from_start_.append(new_node)

    def checkNodeCollision(self, current_node:Node):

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
            
        def getTraversedPoses(from_node:Node, to_node:Node, num_interval=20):
            x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
            # half_T = self.dt_ / 2
            # ts = np.linspace(0, half_T, 20) 
            # dt = np.average(np.diff(ts))
            # xs = [x]
            # ys = [y]
            # yaws = [yaw]
            # for i in range(2):
            #     for t in ts:
            #         front_wheel_travel_poly = to_node.front_wheel_.travel_polynomials_[i]
            #         front_wheel_steer_poly = to_node.front_wheel_.steer_polynomials_[i]
            #         rear_wheel_travel_poly = to_node.rear_wheel_.travel_polynomials_[i]
            #         rear_wheel_steer_poly = to_node.rear_wheel_.steer_polynomials_[i]
            #         front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
            #         front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
            #         rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
            #         rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_
            #         vx = 0.5 * (front_speed * math.cos(front_steer) + rear_speed*math.cos(rear_steer))
            #         vy = 0.5 * (front_speed * math.sin(front_steer) + rear_speed*math.sin(rear_steer))
            #         w = (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
            #         x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            #         y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            #         yaw = yaw + w * dt
            #         xs.append(x)
            #         ys.append(y)
            #         yaws.append(yaw)
            # return xs, ys, yaws

        last_node = self.node_lists_from_start_[current_node.parent_idx_]
        # step1 看current_node中心點是否黑色區域
        if checkCenterPostionCollision(current_node.x_, current_node.y_):
            return True
        # step2 看current_node車輪廓是否黑色區域（利用Bresenham方法）
        if checkVehicleGeometryCollision(current_node.x_, current_node.y_, current_node.yaw_):
            return True
        
        # # step3 看插值點中心是否黑色區域＆車輪廓是否黑色區域（插值點數量不用太多）
        # xs, ys, yaws = getTraversedPoses(last_node, current_node)
        # for x, y, yaw in zip(xs, ys, yaws):
        #     if checkCenterPostionCollision(x, y):
        #         return True
        #     if checkVehicleGeometryCollision(x, y, yaw):
        #         return True
        return False

    def addStaticMap(self, map_server:MapServer):
        self.map_ = map_server

    def checkGoalReached(self):

        node = self.node_lists_from_start_[-1]
        dist = (node.x_ - self.goal_node_.x_)**2 + (node.y_ - self.goal_node_.y_)**2
        return dist <= self.tolerance_**2

    def getFinalSolutionFromStartNodeLists(self, terminated_node:Node):
        
        solution = []
        node_in_start_list = copy.deepcopy(terminated_node)
        while not node_in_start_list.parent_idx_ == None:
            solution.append(node_in_start_list)
            node_in_start_list = self.node_lists_from_start_[node_in_start_list.parent_idx_]
        solution.append(self.start_node_)
        solution.reverse()
        return solution


# -----------------------------Functions-----------------------------

def makeStartNode() -> Node:
    x, y, yaw = 1, 1, 0
    v, w = 0, 0
    return Node(x=x, y=y, yaw=yaw, v=v, w=w, parent_idx=None)

def makeGoalNode() -> Node:
    
    x, y, yaw = 15.18, 8.18, 0
    v, w = 0, 0
    return Node(x=x, y=y, yaw=yaw, v=v, w=w, parent_idx=None)

def makeMap() -> MapServer:
    map_server = MapServer()
    # map_server.loadMapImage("empty_map.png", [0, 0], 0.01)
    map_server.loadMapImage("map.png", [0, 0], 0.01)
    # map_server.loadMapImage("map_1.png", [0, 0], 0.01)
    return map_server

def main1():
    p = Planner()
    viz = Visualization()
    w = Writer()

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    map_server = makeMap()
    p.addStaticMap(map_server)

    node_lists_from_start = p.makePlan(start_node=start_node, goal_node=goal_node)
    viz.plotMap(map_server)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
    viz.plotPath(node_lists=node_lists_from_start)
    if p.goal_reached_:
        viz.markAnswerNodes(p.final_trajectory_)
        viz.plotVehicle(p.final_trajectory_)
        # w.saveTrajectoryAsCSV(trajectory=p.final_trajectory_)
    viz.vizOn()


if __name__ == '__main__' :

    main1()