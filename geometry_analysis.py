#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
from pathlib import Path
import random
import math
import numpy as np
import matplotlib.pyplot as plt
import csv
from viz import CircleShapedViz, RectangleShapedViz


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

def pathSmoothingBySplineMethod(nodes:list[Node], max_curvature=0.1) -> list[BezierNode]:
        
    def computeCubicPoints(start_node:Node, mid_node:Node, end_node:Node, max_curvature=0.1):
    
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
        return first_bezier_points, second_bezier_points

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
        first_bezier_control_points, second_bezier_control_points = computeCubicPoints(start_node=start_node, mid_node=mid_node, end_node=end_node, max_curvature=max_curvature)
        new_bezier_node = BezierNode(
            start_node=start_node, mid_node=mid_node, end_node=end_node, 
            first_bezier_control_points=first_bezier_control_points, second_bezier_control_points=second_bezier_control_points)
        bezier_nodes.append(new_bezier_node)
    return bezier_nodes

def computeSmoothPath(bezier_nodes:list[BezierNode]):

    def comb(n, k):
        return math.factorial(n) // (math.factorial(k) * math.factorial(n-k))

    def getBezierCurve(points):
        n = len(points) - 1
        return lambda t: sum(comb(n, i)*t**i * (1-t)**(n-i)*points[i] for i in range(n+1))

    def evaluateBezier(bezier_points, total=30):
        bezier = getBezierCurve(points=bezier_points)
        new_points = np.array([bezier(t) for t in np.linspace(0, 1, total)])
        return new_points[:, 0], new_points[:, 1]

    def computeBezierCurveOrientation(control_points, total=30):
        orientations = []
        control_points_front_parts = control_points[0:len(control_points)-1]
        control_points_rear_parts = control_points[1:len(control_points)]
        dbx1, dby1 = evaluateBezier(bezier_points=control_points_front_parts, total=total)
        dbx2, dby2 = evaluateBezier(bezier_points=control_points_rear_parts, total=total)
        diff_bx = (dbx1 - dbx2)
        diff_by = (dby1 - dby2)
        for dy, dx in zip(diff_by, diff_bx):
            yaw = math.atan2(dy, dx)
            yaw = transformAngleTo2PiRange(yaw)
            orientations.append(yaw)
        return np.array(orientations)

    def interpolateLocalPath(x1, y1, yaw1, x2, y2, yaw2, total=30):
        xs = np.linspace(x1, x2, total)
        ys = np.linspace(y1, y2, total)
        yaws = np.linspace(yaw1, yaw2, total)
        return xs, ys, yaws
        
    pts_x = []
    pts_y = []
    pts_yaw = []
    interpolate_start_x, interpolate_start_y, interpolate_start_yaw = None, None, None
    interpolate_end_x, interpolate_end_y, interpolate_end_yaw = None, None, None

    for i, node in enumerate(bezier_nodes):
        
        if i == 0:
            interpolate_start_x = node.start_node_.x_
            interpolate_start_y = node.start_node_.y_
            interpolate_start_yaw = node.start_node_.yaw_

        interpolate_end_x = node.first_bezier_control_points_[0][0]
        interpolate_end_y = node.first_bezier_control_points_[0][1]
        interpolate_end_yaw = node.start_node_.yaw_

        xs_from_start_to_bezier, ys_from_start_to_bezier, yaws_from_start_to_bezier = interpolateLocalPath(
            x1=interpolate_start_x, y1=interpolate_start_y, yaw1=interpolate_start_yaw,
            x2=interpolate_end_x, y2=interpolate_end_y, yaw2=interpolate_end_yaw
        )

        for x, y, yaw in zip(xs_from_start_to_bezier, ys_from_start_to_bezier, yaws_from_start_to_bezier):
            pts_x.append(x)
            pts_y.append(y)
            pts_yaw.append(yaw)

        first_bezier_x, first_bezier_y = evaluateBezier(node.first_bezier_control_points_)
        second_bezier_x, second_bezier_y = evaluateBezier(node.second_bezier_control_points_)
        first_bezier_yaw = computeBezierCurveOrientation(node.first_bezier_control_points_)
        second_bezier_yaw = computeBezierCurveOrientation(node.second_bezier_control_points_)

        smooth_x = np.hstack((first_bezier_x, second_bezier_x))
        smooth_y = np.hstack((first_bezier_y, second_bezier_y))
        smooth_yaw = np.hstack([first_bezier_yaw, second_bezier_yaw])

        for x, y, yaw in zip(smooth_x, smooth_y, smooth_yaw):
            if math.isnan(x) or math.isnan(y) or math.isnan(yaw):
                continue
            pts_x.append(x)
            pts_y.append(y)
            pts_yaw.append(yaw)

        if i == len(bezier_nodes) - 1:
            interpolate_start_x = node.second_bezier_control_points_[3][0]
            interpolate_start_y = node.second_bezier_control_points_[3][1]
            interpolate_start_yaw = node.end_node_.yaw_
            interpolate_end_x = node.end_node_.x_
            interpolate_end_y = node.end_node_.y_
            interpolate_end_yaw = node.end_node_.yaw_
            xs_from_start_to_bezier, ys_from_start_to_bezier, yaws_from_start_to_bezier = interpolateLocalPath(
                x1=interpolate_start_x, y1=interpolate_start_y, yaw1=interpolate_start_yaw,
                x2=interpolate_end_x, y2=interpolate_end_y, yaw2=interpolate_end_yaw
            )
            for x, y, yaw in zip(xs_from_start_to_bezier, ys_from_start_to_bezier, yaws_from_start_to_bezier):
                pts_x.append(x)
                pts_y.append(y)
                pts_yaw.append(yaw)

        interpolate_start_x = node.second_bezier_control_points_[3][0]
        interpolate_start_y = node.second_bezier_control_points_[3][1]
        interpolate_start_yaw = node.end_node_.yaw_

    return pts_x, pts_y, pts_yaw

# -----------------------------Main-----------------------------

def main1():
    max_curvature = 0.1
    rrt_trajectory_filename = 'srrt_trajectory.csv'
    nodes = readTrajectoryCSV(csv_filename=rrt_trajectory_filename)
    bezier_nodes = pathSmoothingBySplineMethod(nodes=nodes, max_curvature=max_curvature)
    points_x, points_y, points_yaw = computeSmoothPath(bezier_nodes=bezier_nodes)
    
    circle_viz = CircleShapedViz(circle_radius=1, color='green')
    circle_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    circle_viz.vizOn()

    rectangle_viz = RectangleShapedViz(length=1.5, width=0.6, color='blue')
    rectangle_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    rectangle_viz.vizOn()

if __name__ == '__main__':

    main1()