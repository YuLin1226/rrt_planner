#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import random
import math
import numpy as np

class Node:

    def __init__(self, x, y, level) -> None:
        self.x_ = x
        self.y_ = y
        self.level_ = level

class Planner:
    def __init__(self) -> None:
        
        self.sampling_range_x = [0, 30]
        self.sampling_range_y = [0, 30]

        self.start_node_ = None
        self.goal_node_ = None
        self.nodes_ = list()

    def makePlan(self):
        pass

    def sample(self, sample_thres=50):

        if random.randint(0, 100) > sample_thres:
            return Node(
                x=random.uniform(self.sampling_range_x[0], self.sampling_range_x[1]),
                y=random.uniform(self.sampling_range_y[0], self.sampling_range_y[1])
            )
        else:
            return Node(
                x=self.goal_node_.x_,
                y=self.goal_node_.y_
            )

    def nodeSelect(self, sample:Node):

        def sortByDistance(sample:Node):
            dist_list = [(node.x_ - sample.x_)**2 + (node.y_ - sample.y_)**2 for node in self.nodes_]
            sorted_dist_indices = [i for i, dist in sorted(enumerate(dist_list), key=lambda x: x[1])]
            return sorted_dist_indices
        
        def selectByReachability(sorted_dist_indices):
            # 依照最近的開始檢查Reachability
            # 如果level<2，可以直接長
            # 如果level>=2，要利用可執行角度（Gamma）來檢查。通過直接Return該節點，不行就下一個。
            pass

        sorted_dist_indices = sortByDistance(sample=sample)
        selected_node = selectByReachability(sorted_dist_indices=sorted_dist_indices)
        return selected_node
    
    def nodeExpand(self):
        pass

    
    def checkNodeCollision(self):
        pass

    def checkGoalReached(self):
        pass
        
    def getSolution(self):
        pass

    def pathSmoothingBySplineMethod(self):
        pass

# -----------------------------Functions-----------------------------

def makeStartNode():
    pass

def makeGoalNode():
    pass

def makeMap():
    pass

def main1():
    pass


if __name__ == '__main__' :

    main1()
