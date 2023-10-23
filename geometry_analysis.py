#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
from pathlib import Path
import random
import math
import numpy as np
import matplotlib.pyplot as plt
import csv


class Node:
    def __init__(self, x, y, yaw, parent_idx, level) -> None:
        self.x_ = x
        self.y_ = y
        self.yaw_ = yaw
        self.parent_idx_ = parent_idx
        self.level_ = level

class BezierNode:
    def __init__(self, start_node:Node, mid_node:Node, end_node:Node, first_bezier_control_points, second_bezier_control_points) -> None:
        self.start_node_ = start_node
        self.mid_node_ = mid_node
        self.end_node_ = end_node
        self.first_bezier_control_points_ = first_bezier_control_points
        self.second_bezier_control_points_ = second_bezier_control_points

# -----------------------------Tool-----------------------------

def transformAngleTo2PiRange(angle):
    if angle < 0:
        return angle + math.pi * 2
    return angle

def readTrajectoryCSV(csv_filename) -> list[Node]:
    
    # We compute Yaw on our own now, 
    # but it should be retrieved from csv in the future, that is, 
    # planner should take this responsibility.
    def computeYaw(x1, y1, x2, y2):
        return transformAngleTo2PiRange(math.atan2(y2 - y1, x2 - x1))

    def makeNode(x, y, yaw, parent_idx, level):
        return Node(x=x, y=y, yaw=yaw, parent_idx=parent_idx, level=level)
    
    obj_list = list()
    with open(file=csv_filename, newline='') as csvfile:
        rows = csv.reader(csvfile)
        for i, row in enumerate(rows):
            if i == 0:
                continue
            x = float(row[0])
            y = float(row[1])
            level = int(row[3])
            if i == 1:
                parent_idx = None
            else:
                parent_idx = int(row[2])
            obj_from_csv = [x, y, parent_idx, level]
            obj_list.append(obj_from_csv)
    
    nodes = list()
    for i, obj in enumerate(obj_list):
        x, y, parent_idx, level = obj
        if i != len(obj_list) - 1:
            yaw = computeYaw(x1=x, y1=y, x2=obj_list[i+1][0], y2=obj_list[i+1][1])
        else:
            yaw = yaw
        nodes.append(makeNode(x=x, y=y, yaw=yaw, parent_idx=parent_idx, level=level))
    return nodes

def pathSmoothingBySplineMethod(nodes:list[Node], max_curvature=0.1):
        
    def computeCubicCurves(start_node:Node, mid_node:Node, end_node:Node, max_curvature=0.1):
    
        def comb(n, k):
            return math.factorial(n) // (math.factorial(k) * math.factorial(n-k))

        def getBezierCurve(points):
            n = len(points) - 1
            return lambda t: sum(comb(n, i)*t**i * (1-t)**(n-i)*points[i] for i in range(n+1))

        def getUnitVector(from_x, from_y, to_x, to_y):
            vector = np.array([to_x - from_x, to_y - from_y])
            unit_vector = vector / np.linalg.norm(vector)
            return unit_vector

        c1 = 7.2364
        c2 = 2 * (math.sqrt(6) - 1) / 5
        c3 = (c2 + 4) / (c1 + 6)
        c4 = (c2 + 4)**2 / (54 * c3)

        theta_1 = math.atan2(mid_node.y_ - start_node.y_, mid_node.x_ - start_node.x_)
        theta_2 = math.atan2(end_node.y_ - mid_node.y_, end_node.x_ - mid_node.x_)
        theta_1 = transformAngleTo2PiRange(angle=theta_1)
        theta_2 = transformAngleTo2PiRange(angle=theta_2)
        gamma = abs(theta_2 - theta_1)
        beta = gamma / 2
        d = (c4 * math.sin(beta)) / (max_curvature * (math.cos(beta)**2))
        hb = he = c3 * d
        gb = ge = c2 * c3 * d
        kb = ke = d * (6 * c3 * math.cos(beta)) / (c2 + 4)

        u1 = getUnitVector(from_x=mid_node.x_, from_y=mid_node.y_, to_x=start_node.x_, to_y=start_node.y_)
        u2 = getUnitVector(from_x=mid_node.x_, from_y=mid_node.y_, to_x=end_node.x_, to_y=end_node.y_)

        B0 = np.array([mid_node.x_ + d * u1[0], mid_node.y_ + d * u1[1]])
        B1 = B0 - gb * u1
        B2 = B1 - hb * u1
        E0 = np.array([mid_node.x_ + d * u2[0], mid_node.y_ + d * u2[1]])
        E1 = E0 - ge * u2
        E2 = E1 - he * u2

        ud = getUnitVector(from_x=B2[0], from_y=B2[1], to_x=E2[0], to_y=E2[1])
        B3 = B2 + kb * ud
        E3 = E2 - ke * ud

        first_bezier_points = np.stack([B0, B1, B2, B3])
        second_bezier_points = np.stack([E3, E2, E1, E0])

        first_bezier_curve_in_lambda_form = getBezierCurve(first_bezier_points)
        second_bezier_curve_in_lambda_form = getBezierCurve(second_bezier_points)
        return first_bezier_curve_in_lambda_form, second_bezier_curve_in_lambda_form

    bezier_nodes = []
    for node in nodes:
        
        if node.level_ < 2:
            continue
        
        end_node = node
        mid_node = nodes[end_node.parent_idx_]
        start_node = nodes[mid_node.parent_idx_]

        first_bezier_curve_in_lambda_form, second_bezier_curve_in_lambda_form = computeCubicCurves(start_node=start_node, mid_node=mid_node, end_node=end_node, max_curvature=max_curvature)
        new_bezier_node = BezierNode(
            start_node=start_node, mid_node=mid_node, end_node=end_node, 
            first_cubic_curve=first_bezier_curve_in_lambda_form, second_cubic_curve=second_bezier_curve_in_lambda_form)
        bezier_nodes.append(new_bezier_node)
    
    return bezier_nodes

def computeSmoothPath(bezier_nodes:list[BezierNode]):

    def evaluateBezier(bezier, total=30):
        new_points = np.array([bezier(t) for t in np.linspace(0, 1, total)])
        return new_points[:, 0], new_points[:, 1]

    for node in bezier_nodes:
        
        pts_x = []
        pts_y = []

        first_bezier_x, first_bezier_y = evaluateBezier(node.first_cubic_curve_)
        second_bezier_x, second_bezier_y = evaluateBezier(node.second_cubic_curve_)

        smooth_x = np.hstack((first_bezier_x, second_bezier_x))
        smooth_y = np.hstack((first_bezier_y, second_bezier_y))

        for x, y in zip(smooth_x, smooth_y):
            if math.isnan(x) or math.isnan(y):
                continue
            pts_x.append(x)
            pts_y.append(y)

    return pts_x, pts_y

# -----------------------------Main-----------------------------

def main1():
    max_curvature = 0.1
    rrt_trajectory_filename = 'srrt_trajectory.csv'
    nodes = readTrajectoryCSV(csv_filename=rrt_trajectory_filename)
    bezier_nodes = pathSmoothingBySplineMethod(nodes=nodes, max_curvature=max_curvature)
    points_x, points_y = computeSmoothPath(bezier_nodes=bezier_nodes)

if __name__ == '__main__':

    main1()