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
        pass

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

    def findNearestNodeIndex(self):
        pass
    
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
