#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import math
import copy
import numpy as np
from csv_writer import Writer
from viz import Visualization
from map_server import MapServer

class Node:
    def __init__(self, x, y, yaw, v, w, parent_idx) -> None:
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.v_ = v
        self.w_ = w
        self.parent_idx_ = parent_idx
        self.map_ = None

class Planner:

    def __init__(self) -> None:
        self.node_lists_from_start_ = []
        self.goal_reached_ = False
        self.final_trajectory_ = None
        self.search_area_ = [[-10,30], [-10,30]]
        self.linear_v_max_ = 0.47
        self.angular_v_max_ = np.deg2rad(30)

    def makePlan(self, start_node):
        self.start_node_ = start_node
        # add start node to lists
        self.node_lists_from_start_.append(self.start_node_)


        for i in range(self.iteration_nums_):

            # from start
            # Step 1 : sample
            sample = self.sample(from_start_node=True)
            # Step 2 : find nearest node
            nearest_node_idx = self.findNearestNodeIndex(sample=sample, from_start_node=True)
            # Step 3 : node expansion
            self.nodeExpand(nearest_node_idx=nearest_node_idx, from_start_node=True)

            if self.checkGoalReached():
                print("Goal Reached.")
                self.goal_reached_ = True
                self.final_trajectory_ = self.getFinalSolutionFromStartNodeLists(self.node_lists_from_start_[-1])
                break

        return self.node_lists_from_start_
    
    def sample(self):
        
        # 0.3 should be an user-defined param
        if random.randint(0, 100) > 0.3:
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
        
        def getDisplacement(v, w, dt=0.1):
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
            
        def getPathCost(nearest_node, tmp_node, m1, m2):
            dist = (nearest_node.x_ - tmp_node.x_)**2 + (nearest_node.y_ - tmp_node.y_)**2
            dist_cost = m1 * math.sqrt(dist)
            angle = abs(tmp_node.yaw_ - nearest_node.yaw_)
            angle_cost = m2 * angle
            return dist_cost + angle_cost

        cost = None
        new_node = None
        nearest_node = self.node_lists_from_start_[nearest_node_idx]
        v_candidate = np.linspace(0, self.linear_v_max_, 20) 
        w_candidate = np.linspace(0, self.angular_v_max_, 20) 

        for v in v_candidate:
            for w in w_candidate:
                dx, dy, dyaw = getDisplacement(v, w)
                x_tmp = nearest_node.x_ + (dx * math.cos(nearest_node.yaw_) - dy * math.sin(nearest_node.yaw_))
                y_tmp = nearest_node.y_ + (dx * math.sin(nearest_node.yaw_) + dy * math.cos(nearest_node.yaw_))
                yaw_tmp = math.atan2(math.sin(nearest_node.yaw_ + dyaw), math.cos(nearest_node.yaw_ + dyaw))
                tmp_node = None
                tmp_cost = getPathCost(nearest_node, tmp_node)
                
                # Need to add obstacle check here.
    
                if cost is None:
                    cost = tmp_cost
                    new_node = tmp_node
                    continue
                if tmp_cost < cost:
                    cost = tmp_cost
                    new_node = tmp_node
        
        return new_node

    def addStaticMap(self, map_server:MapServer):
        self.map_ = map_server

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
    map_server.loadMapImage("map.png", [0, 0], 0.01)
    return map_server

def main1():
    p = Planner()
    viz = Visualization()
    w = Writer()

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    map_server = makeMap()
    p.addStaticMap(map_server)

    node_lists_from_start = p.makePlan(start_node=start_node)
    viz.plotMap(map_server)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
    viz.plotPath(node_lists=node_lists_from_start)
    if p.goal_reached_:
        viz.markAnswerNodes(p.final_trajectory_)
        # viz.plotVehicle(p.final_trajectory_)
        w.saveTrajectoryAsCSV(trajectory=p.final_trajectory_)
    viz.vizOn()


if __name__ == '__main__' :

    main1()