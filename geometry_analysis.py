#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
from pathlib import Path
import random
import math
import numpy as np
import matplotlib.pyplot as plt
import csv
import cv2
from viz import CircleShapedViz, TangentialViz, CarlikeViz, CrabViz, DiffViz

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

def makeBezierNodesFromNodes(nodes:list[Node], max_curvature=0.1) -> list[BezierNode]:
        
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
        kb = ke = d * (6 * c3 * abs(math.cos(beta))) / (c2 + 4)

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

def makeSmoothPathFromBezierNodes(bezier_nodes:list[BezierNode]):

    def makeBezierSegment(first_control_points, second_control_points, total=5):

        def evaluateBezier(control_points, total):

            def comb(n, k):
                return math.factorial(n) // (math.factorial(k) * math.factorial(n-k))
            
            def getBezierCurve(control_points):
                n = len(control_points) - 1
                return lambda t: sum(comb(n, i)*t**i * (1-t)**(n-i)*control_points[i] for i in range(n+1))
            
            bezier = getBezierCurve(control_points=control_points)
            new_points = np.array([bezier(t) for t in np.linspace(0, 1, total)])
            return new_points[:, 0], new_points[:, 1]

        def computeBezierCurveOrientation(control_points, total):
            orientations = []
            control_points_front_parts = control_points[0:len(control_points)-1]
            control_points_rear_parts = control_points[1:len(control_points)]
            dbx1, dby1 = evaluateBezier(control_points=control_points_front_parts, total=total)
            dbx2, dby2 = evaluateBezier(control_points=control_points_rear_parts, total=total)
            diff_bx = (dbx2 - dbx1)
            diff_by = (dby2 - dby1)
            for dy, dx in zip(diff_by, diff_bx):
                yaw = math.atan2(dy, dx)
                yaw = transformAngleTo2PiRange(yaw)
                orientations.append(yaw)
            return np.array(orientations)
        
        first_bezier_x, first_bezier_y = evaluateBezier(first_control_points, total=total)
        second_bezier_x, second_bezier_y = evaluateBezier(second_control_points, total=total)
        first_bezier_yaw = computeBezierCurveOrientation(first_control_points, total=total)
        second_bezier_yaw = computeBezierCurveOrientation(second_control_points, total=total)
        smooth_x = np.hstack((first_bezier_x, second_bezier_x)).tolist()
        smooth_y = np.hstack((first_bezier_y, second_bezier_y)).tolist()
        smooth_yaw = np.hstack([first_bezier_yaw, second_bezier_yaw]).tolist()
        return smooth_x, smooth_y, smooth_yaw

    def makeStraightLineSegment(start_x, start_y, start_yaw, end_x, end_y, end_yaw, total=10):
    
        def interpolateLocalPath(start_x, start_y, start_yaw, end_x, end_y, end_yaw, total):
            xs = np.linspace(start_x, end_x, total)
            ys = np.linspace(start_y, end_y, total)
            yaws = np.linspace(start_yaw, end_yaw, total)
            return xs.tolist(), ys.tolist(), yaws.tolist()

        return interpolateLocalPath(start_x=start_x, start_y=start_y, start_yaw=start_yaw, end_x=end_x, end_y=end_y, end_yaw=end_yaw, total=total)     

    def onlyStraightLineNeeded(bezeir_node:BezierNode):

        for control_point in bezeir_node.first_bezier_control_points_:
            if math.isnan(control_point[0]) or math.isnan(control_point[1]):
                return True
        for control_point in bezeir_node.second_bezier_control_points_:
            if math.isnan(control_point[0]) or math.isnan(control_point[1]):
                return True
        return False

    xs = []
    ys = []
    yaws = []

    for i, bezier_node in enumerate(bezier_nodes):

        if i == 0:
            continue
            start_x = bezier_node.start_node_.x_
            start_y = bezier_node.start_node_.y_
            start_yaw = bezier_node.start_node_.yaw_
            end_x = (bezier_node.mid_node_.x_ + bezier_node.end_node_.x_) / 2
            end_y = (bezier_node.mid_node_.y_ + bezier_node.end_node_.y_) / 2
            end_yaw = bezier_node.mid_node_.yaw_
        elif i == len(bezier_nodes) - 1:
            start_x = (bezier_node.start_node_.x_ + bezier_node.mid_node_.x_) / 2
            start_y = (bezier_node.start_node_.y_ + bezier_node.mid_node_.y_) / 2
            start_yaw = bezier_node.start_node_.yaw_
            end_x = bezier_node.end_node_.x_
            end_y = bezier_node.end_node_.y_
            end_yaw = bezier_node.mid_node_.yaw_
        else:
            start_x = (bezier_node.start_node_.x_ + bezier_node.mid_node_.x_) / 2
            start_y = (bezier_node.start_node_.y_ + bezier_node.mid_node_.y_) / 2
            start_yaw = bezier_node.start_node_.yaw_
            end_x = (bezier_node.mid_node_.x_ + bezier_node.end_node_.x_) / 2
            end_y = (bezier_node.mid_node_.y_ + bezier_node.end_node_.y_) / 2
            end_yaw = bezier_node.mid_node_.yaw_
        
        only_straight_line = onlyStraightLineNeeded(bezeir_node=bezier_node)
        if only_straight_line:
            local_xs, local_ys, local_yaws = makeStraightLineSegment(
                start_x=start_x, start_y=start_y, start_yaw=start_yaw, 
                end_x=end_x, end_y=end_y, end_yaw=end_yaw)
            # xs = xs + local_xs
            # ys = ys + local_ys
            # yaws = yaws + local_yaws
        else:
            local_smooth_xs, local_smooth_ys, local_smooth_yaws = makeBezierSegment(
                first_control_points=bezier_node.first_bezier_control_points_,
                second_control_points=bezier_node.second_bezier_control_points_)
            front_local_xs, front_local_ys, front_local_yaws = makeStraightLineSegment(
                start_x=start_x, start_y=start_y, start_yaw=start_yaw, 
                end_x=local_smooth_xs[0], end_y=local_smooth_ys[0], end_yaw=local_smooth_yaws[0])
            rear_local_xs, rear_local_ys, rear_local_yaws = makeStraightLineSegment(
                start_x=local_smooth_xs[-1], start_y=local_smooth_ys[-1], start_yaw=local_smooth_yaws[-1], 
                end_x=end_x, end_y=end_y, end_yaw=end_yaw)
            # xs = xs + front_local_xs + local_smooth_xs + rear_local_xs
            # ys = ys + front_local_ys + local_smooth_ys + rear_local_ys
            # yaws = yaws + front_local_yaws + local_smooth_yaws + rear_local_yaws
            xs = xs + local_smooth_xs
            ys = ys + local_smooth_ys
            yaws = yaws + local_smooth_yaws
            
    return xs, ys, yaws

def computeAreaCoverage(xs:list(), ys:list(), yaws:list(), length:float, width:float, wheel_base:float, mode:str, resolution=0.01):

    def makeVehiclePolygonVertices(x:float, y:float, yaw:float, length:float, width:float, wheel_base:float, mode:str):

        def makeCrabPolygonVertices(x:float, y:float, yaw:float, length:float, width:float):
            half_length = length / 2
            half_width = width / 2
            x1 = x - half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = y - half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = x + half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = y + half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = x + half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = y + half_length * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = x - half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = y - half_length * math.sin(yaw) + half_width * math.cos(yaw)
            return [x1, x2, x3, x4], [y1, y2, y3, y4]

        def makeTangentialPolygonVertices(x:float, y:float, yaw:float, length:float, width:float):
            
            half_length = length / 2
            half_width = width / 2
            x1 = x - half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = y - half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = x + half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = y + half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = x + half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = y + half_length * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = x - half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = y - half_length * math.sin(yaw) + half_width * math.cos(yaw)
            return [x1, x2, x3, x4], [y1, y2, y3, y4]

        def makeCarlikePolygonVertices(x:float, y:float, yaw:float, length:float, width:float, wheel_base:float):
            
            half_length = length / 2
            half_width = width / 2
            lf = half_length + wheel_base / 2
            lr = half_length - wheel_base / 2
            x1 = x - lr * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = y - lr * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = x + lf * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = y + lf * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = x + lf * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = y + lf * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = x - lr * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = y - lr * math.sin(yaw) + half_width * math.cos(yaw)
            return [x1, x2, x3, x4], [y1, y2, y3, y4]
        
        def makeDiffPolygonVertices(x:float, y:float, yaw:float, length:float, width:float, wheel_base:float):
            
            yaw = yaw + math.pi/2
            half_length = length / 2
            half_width = width / 2
            lf = half_length + wheel_base / 2
            lr = half_length - wheel_base / 2
            x1 = x - lr * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = y - lr * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = x + lf * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = y + lf * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = x + lf * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = y + lf * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = x - lr * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = y - lr * math.sin(yaw) + half_width * math.cos(yaw)
            return [x1, x2, x3, x4], [y1, y2, y3, y4]

        if mode == 'Crab':
            vertices_x, vertices_y = makeCrabPolygonVertices(x=x, y=y, yaw=yaw, length=length, width=width)
        elif mode == 'Tangential':
            vertices_x, vertices_y = makeTangentialPolygonVertices(x=x, y=y, yaw=yaw, length=length, width=width)
        elif mode == 'Carlike':
            vertices_x, vertices_y = makeCarlikePolygonVertices(x=x, y=y, yaw=yaw, length=length, width=width, wheel_base=wheel_base)
        elif mode == 'Diff':
            vertices_x, vertices_y = makeDiffPolygonVertices(x=x, y=y, yaw=yaw, length=length, width=width, wheel_base=wheel_base)
        else:
            print("Mode Error, unable to make polygon vertices.")
            return [], []

        return vertices_x, vertices_y

    def mapVerticesToGridPoints(vertices_x:list[float], vertices_y:list[float], resolution:float):
        grids_x, grids_y = list(), list()

        for x, y in zip(vertices_x, vertices_y):

            grid_x = int(x / resolution)
            grid_y = int(y / resolution)

            grids_x.append(grid_x)
            grids_y.append(grid_y)

        return grids_x, grids_y

    def calculateAreaCoverage(env):
        return np.sum(env)
    
    env = np.zeros((1000, 1000))
    for x, y, yaw in zip(xs, ys, yaws):
        if mode == "Crab":
            yaw = yaws[0]
        vertices_x, vertices_y = makeVehiclePolygonVertices(x=x, y=y, yaw=yaw, length=length, width=width, wheel_base=wheel_base, mode=mode)
        grids_x, grids_y = mapVerticesToGridPoints(vertices_x=vertices_x, vertices_y=vertices_y, resolution=resolution)
        polygon_pts = np.array(list(zip(grids_x, grids_y)), np.int32)
        cv2.fillPoly(env, [polygon_pts], color=1)

    viz_env = cv2.flip(env, 0)
    cv2.imshow("Filled Polygon", viz_env)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    area_coverage = calculateAreaCoverage(env=env)
    print("Area covered by " + mode + " mode: %i"%(area_coverage))
    return area_coverage

# -----------------------------Main-----------------------------

def main1():

    # This geometry_analysis.py is designed for analyzing path generated by spline-based rrt.
    max_curvature = 10
    rrt_trajectory_filename = 'customized_trajectory.csv'
    nodes = readTrajectoryCSV(csv_filename=rrt_trajectory_filename)
    bezier_nodes = makeBezierNodesFromNodes(nodes=nodes, max_curvature=max_curvature)
    points_x, points_y, points_yaw = makeSmoothPathFromBezierNodes(bezier_nodes=bezier_nodes)
    
    # circle_viz = CircleShapedViz(circle_radius=1, color='green')
    # circle_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    # circle_viz.vizOn()

    length = 1.0
    width = 0.6
    wheel_base = 0.8

    fig, _ = plt.subplots(figsize=(10, 6))

    crab_viz = CrabViz(fig=fig, length=length, width=width, color='green')
    crab_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    crab_area = computeAreaCoverage(xs=points_x, ys=points_y, yaws=points_yaw, length=length, width=width, wheel_base=wheel_base, mode='Crab')
    # crab_viz.setTitle(title='Covered area by GBM with CRAB mode.')
    # crab_viz.vizOn()

    tangential_viz = TangentialViz(fig=fig, length=length, width=width, color='blue')
    tangential_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    tangential_area = computeAreaCoverage(xs=points_x, ys=points_y, yaws=points_yaw, length=length, width=width, wheel_base=wheel_base, mode='Tangential')
    # tangential_viz.setTitle(title='Covered area by GBM with TANGENTIAL mode.')
    # tangential_viz.vizOn()

    # carlike_viz = CarlikeViz(fig=fig, length=length, width=width, wheel_base=wheel_base, color='#ADD8E6')
    # carlike_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    # carlike_area = computeAreaCoverage(xs=points_x, ys=points_y, yaws=points_yaw, length=length, width=width, wheel_base=wheel_base, mode='Carlike')
    # carlike_viz.setTitle(title='Covered area by different motion modes.')
    # carlike_viz.vizOn()

    diff_viz = DiffViz(fig=fig, length=length, width=width, color='red')
    diff_viz.plotVehicle(xs=points_x, ys=points_y, yaws=points_yaw)
    diff_area = computeAreaCoverage(xs=points_x, ys=points_y, yaws=points_yaw, length=length, width=width, wheel_base=wheel_base, mode='Diff')
    diff_viz.setTitle(title='Covered area by different motion modes.')
    diff_viz.vizOn()


if __name__ == '__main__':

    main1()