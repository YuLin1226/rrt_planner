#!/usr/bin/python3
# -*- coding: UTF-8 -*-
import math
import numpy as np
from kbrrt import Node
import matplotlib.pyplot as plt
import csv
from numpy import seterr


class ContinuityAnalysis:

    def retriveTrajectoryFromCSV(self, file_name):
        node_lists = []
        with open(file_name, newline='') as csvfile:
            rows = csv.reader(csvfile)
            skip_first = True
            for row in rows:
                if skip_first:
                    skip_first = False
                    continue
                node = []
                for element in row:    
                    node.append(float(element))
                node_lists.append(node)
        return node_lists

    def interpolateNodesToGetFullTrajectory(self, node_lists, num_interval=100):
        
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

        pts_x, pts_y, pts_yaw = list(), list(), list()
        pts_v, pts_w = list(), list()

        for i, node in enumerate(node_lists):
            if i == 0:
                # skip first
                continue
            time_period = node[5] - node_lists[i-1][5]
            ts = np.linspace(0, time_period, num_interval) 

            from_node_x = node_lists[i-1][0]
            from_node_y = node_lists[i-1][1]
            from_node_yaw = node_lists[i-1][2]
            to_node_v = node_lists[i][3]
            to_node_w = node_lists[i][4]

            for t in ts:
                dx, dy, dyaw = getDisplacement(to_node_v, to_node_w, t)
                x = from_node_x + (dx * math.cos(from_node_yaw) - dy * math.sin(from_node_yaw))
                y = from_node_y + (dx * math.sin(from_node_yaw) + dy * math.cos(from_node_yaw))
                yaw = math.atan2(math.sin(from_node_yaw + dyaw), math.cos(from_node_yaw + dyaw))
                pts_x.append(x)
                pts_y.append(y)
                pts_yaw.append(yaw)
                pts_v.append(to_node_v)
                pts_w.append(to_node_w)
        return pts_x, pts_y, pts_yaw, pts_v, pts_w

    def analyseByKinematicEquations(self, node_lists):
        
        def compute1stStateDerivative(vx, theta):
            dx = vx * math.cos(theta)
            dy = vx * math.sin(theta)
            dtheta = w
            return dx, dy, dtheta
        
        def compute2ndStateDerivative(vx, dtheta, theta):
            ddx = - vx * dtheta * math.sin(theta)
            ddy = + vx * dtheta * math.cos(theta)
            ddtheta = dw
            return ddx, ddy, ddtheta

        def computeCurvature(dx, dy, ddx, ddy):
            try:
                return abs(ddx * dy - dx * ddy) / ((dx**2 + dy**2)**(3/2))
            except:
                print("dx: ",dx)
                print("dy: ",dy)
                print("ddx: ",ddx)
                print("ddy: ",ddy)

        # 1. Get Full Traj (After Interpolation)
        cx, cy, cyaw, cv, cw = self.interpolateNodesToGetFullTrajectory(node_lists)
        # 2. Use equations to calculate curvature.
        curvature = []
        for x, y, yaw, vx, w, i in zip(cx, cy, cyaw, cv, cw, range(len(cx))):
            if i == 0:
                continue
            dx, dy, dtheta = compute1stStateDerivative(vx, yaw)
            ddx, ddy, ddtheta = compute2ndStateDerivative(vx, dtheta, yaw)
            k = computeCurvature(dx, dy, ddx, ddy)
            curvature.append(k)
        return curvature
        
if __name__ == '__main__':

    seterr(all='raise')

    CA = ContinuityAnalysis()
    node_lists = CA.retriveTrajectoryFromCSV('output.csv')
    curvature = CA.analyseByKinematicEquations(node_lists)
    
    plt.plot(range(len(curvature)), curvature, 'k-')
    plt.ylabel("Curvature")
    plt.xlabel("Time (Unit: 0.01s)")
    plt.show()


    