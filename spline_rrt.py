#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import math
import numpy as np
import matplotlib.pyplot as plt

class Node:

    def __init__(self, x, y, parent_idx, level) -> None:
        self.x_ = x
        self.y_ = y
        self.parent_idx_ = parent_idx
        self.level_ = level

class BezierNode:

    def __init__(self, start_node:Node, mid_node:Node, end_node:Node) -> None:
        
        self.start_node_ = start_node
        self.mid_node_ = mid_node
        self.end_node_ = end_node
        self.first_cubic_curve_ = None
        self.second_cubic_curve_ = None

    @staticmethod
    def computeCubicCurves(start_node:Node, mid_node:Node, end_node:Node):
        pass

class Planner:
    def __init__(self) -> None:
        
        self.sampling_range_x = [0, 30]
        self.sampling_range_y = [0, 30]

        self.start_node_ = None
        self.goal_node_ = None
        self.nodes_ = list()

        self.iteration_nums_ = 1000
        self.sample_thres_ = 50
        self.expand_dist_ = 10
        self.reachable_angle_ = np.deg2rad(45)

    def makePlan(self, start_node, goal_node):

        self.start_node_ = start_node
        self.goal_node_ = goal_node
        self.nodes_.append(self.start_node_)

        for i in range(self.iteration_nums_):

            sample = self.sample(sample_thres=self.sample_thres_)
            selected_node, selected_node_idx = self.nodeSelect(sample=sample)
            if selected_node is None:
                # If return None, it represents there's no possible node for expansion.
                continue

            possible_expansion = self.nodeExpand(sample=sample, selected_node=selected_node, selected_node_idx=selected_node_idx)
            if not possible_expansion:
                # if expansion fails, no need to check goal reached.
                continue

            if self.checkGoalReached():
                print("Goal Reached.")
                self.goal_reached_ = True
                self.final_trajectory_ = self.getFinalSolutionFromStartNodeLists(self.node_lists_from_start_[-1])
                break
        
        return self.nodes_

    def sample(self, sample_thres=50):

        if random.randint(0, 100) > sample_thres:
            return Node(
                x=random.uniform(self.sampling_range_x[0], self.sampling_range_x[1]),
                y=random.uniform(self.sampling_range_y[0], self.sampling_range_y[1]),
                parent_idx=0, level=0
            )
        else:
            return Node(
                x=self.goal_node_.x_,
                y=self.goal_node_.y_,
                parent_idx=0, level=0
            )

    def nodeSelect(self, sample:Node):

        def sortByDistance(sample:Node):
            dist_list = [(node.x_ - sample.x_)**2 + (node.y_ - sample.y_)**2 for node in self.nodes_]
            sorted_dist_indices = [i for i, dist in sorted(enumerate(dist_list), key=lambda x: x[1])]
            return sorted_dist_indices
        
        def selectByReachability(sample:Node, sorted_dist_indices):
            # 依照最近的開始檢查Reachability
            # 如果level<1，可以直接長
            # 如果level>=1，要利用可執行角度（Gamma）來檢查。通過直接Return該節點，不行就下一個。

            def transformAngleTo2PiRange(angle):
                if angle < 0:
                    return angle + math.pi * 2
                return angle

            def checkReachability(sample:Node, last_node:Node, last_last_node:Node, reachable_angle:float):
                theta_1 = math.atan2(last_node.y_ - last_last_node.y_, last_node.x_ - last_last_node.x_)
                theta_2 = math.atan2(sample.y_ - last_node.y_, sample.x_ - last_node.x_)
                theta_1 = transformAngleTo2PiRange(theta_1)
                theta_2 = transformAngleTo2PiRange(theta_2)
                if abs(theta_2 - theta_1) <= reachable_angle:
                    return True
                else:
                    return False

            for idx in sorted_dist_indices:
                if self.nodes_[idx].level_ < 1:
                    return self.nodes_[idx], idx
                else:
                    last_node = self.nodes_[idx]
                    last_last_node = self.nodes_[last_node.parent_idx_]
                    if checkReachability(sample=sample, last_node=last_node, last_last_node=last_last_node, reachable_angle=self.reachable_angle_):
                        return self.nodes_[idx], idx
            # If return None, it represents there's no possible node for expansion.
            return None, None
        sorted_dist_indices = sortByDistance(sample=sample)
        selected_node, selected_node_idx = selectByReachability(sample=sample, sorted_dist_indices=sorted_dist_indices)
        return selected_node, selected_node_idx
    
    def nodeExpand(self, sample:Node, selected_node:Node, selected_node_idx:int):

        def getNewNode(sample:Node, seleted_node:Node, selected_node_idx:int, expand_dist:float):
            theta = math.atan2(sample.y_ - selected_node.y_, sample.x_ - selected_node.x_)
            x = expand_dist * math.cos(theta) + seleted_node.x_
            y = expand_dist * math.sin(theta) + seleted_node.y_
            level = seleted_node.level_ + 1
            parent_idx = selected_node_idx
            return Node(x=x, y=y, parent_idx=parent_idx, level=level)
        
        new_node = getNewNode(sample=sample, seleted_node=selected_node, selected_node_idx=selected_node_idx, expand_dist=self.expand_dist_)
        if not self.checkNodeCollision(node=new_node):
            self.nodes_.append(new_node)
            return True
        else:
            return False
        
    def checkNodeCollision(self, node:Node):
        # True: Collided, False: Free.
        return False

    def checkGoalReached(self):
        pass
        
    def getSolution(self):
        pass

    def pathSmoothingBySplineMethod(self):
        pass

class Visualization:

    def __init__(self) -> None:
        
        self.fig, self.ax = plt.subplots()
        self.map_ = None
        self.show_on_map_ = False

    def plotMap(self, map_server):
        self.map_server_ = map_server
        self.ax.imshow(self.map_server_.map_, cmap='gray', origin='lower')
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
            
            from_x, from_y = self.pointsToShowOnMapOperation(from_node.x_, from_node.y_)
            to_x, to_y = self.pointsToShowOnMapOperation(to_node.x_, to_node.y_)
            pts_x = [from_x, to_x]
            pts_y = [from_y, to_y]
            self.ax.plot(to_x, to_y, 'mo')
            self.ax.plot(pts_x, pts_y, 'm-')

    def vizOn(self):
        plt.show()

# -----------------------------Functions-----------------------------

def makeStartNode(x=0, y=0, level=0):
    return Node(x=x, y=y, level=level, parent_idx=0)

def makeGoalNode(x=100, y=100, level=0):
    return Node(x=x, y=y, level=level, parent_idx=0)

def makeMap():
    pass

def main1():
    
    start_node = makeStartNode(x=0, y=0)
    goal_node = makeGoalNode(x=100, y=100)
    rrt_planner = Planner()
    viz = Visualization()
    nodes = rrt_planner.makePlan(start_node=start_node, goal_node=goal_node)

    viz.plotPath(node_lists=nodes)
    viz.vizOn()

if __name__ == '__main__' :

    main1()
