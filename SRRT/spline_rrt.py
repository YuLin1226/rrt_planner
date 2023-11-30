#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
from pathlib import Path
import random
import math
import numpy as np
import matplotlib.pyplot as plt
import copy
from map_server import MapServer
import csv

BASE = Path(__file__).resolve().parents[0]

class Node:

    def __init__(self, x, y, parent_idx, level) -> None:
        self.x_ = x
        self.y_ = y
        self.parent_idx_ = parent_idx
        self.level_ = level

class BezierNode:

    def __init__(self, start_node:Node, mid_node:Node, end_node:Node, first_cubic_curve, second_cubic_curve) -> None:
        
        self.start_node_ = start_node
        self.mid_node_ = mid_node
        self.end_node_ = end_node
        self.first_cubic_curve_ = first_cubic_curve
        self.second_cubic_curve_ = second_cubic_curve

class Planner:
    def __init__(self) -> None:
        
        self.sampling_range_x = [0, 100]
        self.sampling_range_y = [0, 100]

        self.start_node_ = None
        self.goal_node_ = None
        self.nodes_ = list()

        self.iteration_nums_ = 1000
        self.sample_thres_ = 50
        self.expand_dist_ = 1
        self.reachable_angle_ = np.deg2rad(75)
        self.max_curvature_ = 10
        self.tolerance_ = 0.5
        self.map_server_ = None
        self.final_trajectory_ = []
        self.goal_reached_ = False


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
                self.final_trajectory_ = self.getSolution(self.nodes_[-1])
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

        def checkCenterPostionCollision(x, y):
            x_grid, y_grid = self.map_server_.transformPositionToMapGrid(x, y)
            return self.map_server_.checkCollision(x_grid, y_grid)

        def getTraversedPoses(from_node:Node, to_node:Node, num_interval=20):
            from_x, from_y = from_node.x_, from_node.y_
            to_x, to_y = to_node.x_, to_node.y_
            traversed_x = np.linspace(from_x, to_x, num_interval)
            traversed_y = np.linspace(from_y, to_y, num_interval)
            return traversed_x, traversed_y

        # no map server exists, no need to check collision.
        if self.map_server_ is not None:
            from_node = self.nodes_[node.parent_idx_]
            to_node = node
            traversed_x, traversed_y = getTraversedPoses(from_node=from_node, to_node=to_node, num_interval=20)
            for x, y in zip(traversed_x, traversed_y):
                # True: Collided, False: Free.
                if checkCenterPostionCollision(x, y):
                    return True
        return False

    def checkGoalReached(self):
        node = self.nodes_[-1]
        dist = math.sqrt((node.x_ - self.goal_node_.x_)**2 + (node.y_ - self.goal_node_.y_)**2)
        return dist <= self.tolerance_
    
    def addMapServer(self, map_server:MapServer):
        self.map_server_ = map_server

    def getSolution(self, terminated_node:Node):
        
        solution = []
        nodes = copy.deepcopy(self.nodes_)
        node = copy.deepcopy(terminated_node)
        while not node.parent_idx_ == None:
            solution.append(node)
            node = nodes[node.parent_idx_]
        solution.append(self.start_node_)
        solution.reverse()
        for i, node in enumerate(solution):
            if i == 0:
                continue
            node.parent_idx_ = i-1
        return solution

    def pathSmoothingBySplineMethod(self, nodes:list[Node]):
        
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
            # kb & ke should be positive.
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

            first_bezier_curve_in_lambda_form, second_bezier_curve_in_lambda_form = computeCubicCurves(start_node=start_node, mid_node=mid_node, end_node=end_node, max_curvature=self.max_curvature_)
            new_bezier_node = BezierNode(
                start_node=start_node, mid_node=mid_node, end_node=end_node, 
                first_cubic_curve=first_bezier_curve_in_lambda_form, second_cubic_curve=second_bezier_curve_in_lambda_form)
            bezier_nodes.append(new_bezier_node)
        
        return bezier_nodes

    def getFinalTrajectory(self):
        return self.final_trajectory_


class Visualization:

    def __init__(self) -> None:
        
        self.fig, self.ax = plt.subplots()
        self.map_ = None
        self.show_on_map_ = False

    def plotMap(self, map_server):
        self.map_server_ = map_server
        self.ax.imshow(self.map_server_.map_, cmap='gray', origin='lower', vmin=0, vmax=255)
        self.show_on_map_ = True

    def pointsToShowOnMapOperation(self, x, y):
        if self.show_on_map_:
            x, y = self.map_server_.transformPositionToMapGrid(x, y)
        return x, y

    def plotPath(self, node_lists:list[Node], color='m'):

        for to_node in node_lists:
            if to_node.parent_idx_ == None:
                continue
            from_node = node_lists[to_node.parent_idx_]
            
            from_x, from_y = self.pointsToShowOnMapOperation(from_node.x_, from_node.y_)
            to_x, to_y = self.pointsToShowOnMapOperation(to_node.x_, to_node.y_)
            pts_x = [from_x, to_x]
            pts_y = [from_y, to_y]
            self.ax.plot(to_x, to_y, color=color, marker='o')
            self.ax.plot(pts_x, pts_y, color=color, linestyle='-')

    def plotSmoothPath(self, bezier_nodes:list[BezierNode]):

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
                x, y  = self.pointsToShowOnMapOperation(x, y)
                pts_x.append(x)
                pts_y.append(y)

            self.ax.plot(pts_x, pts_y, 'b-')

    def plotStartAndGoalPoints(self, start_node:Node, goal_node:Node, tolerance:float):
        
        start_x, start_y = self.pointsToShowOnMapOperation(start_node.x_, start_node.y_)
        goal_x, goal_y = self.pointsToShowOnMapOperation(goal_node.x_, goal_node.y_)
        circle_size = tolerance if not self.show_on_map_ else tolerance / self.map_server_.res_
        start_circle = plt.Circle((start_x, start_y), circle_size, fill=True, color="green")
        goal_circle = plt.Circle((goal_x, goal_y), circle_size, fill=True, color="green")
        self.ax.add_patch(start_circle)
        self.ax.add_patch(goal_circle)

    def vizOn(self):
        plt.show()

class Writer:
    @staticmethod
    def saveTrajectoryAsCSV(nodes:list[Node], file_name='srrt_trajectory.csv'):
        with open(file_name, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                ['X', 'Y', 'ParentIndex', 'Level'])

            for node in nodes:
                writer.writerow([node.x_, node.y_, node.parent_idx_, node.level_])
        print("File: "+file_name+" is saved.")

# -----------------------------Math Tool-----------------------------

def transformAngleTo2PiRange(angle):
    if angle < 0:
        return angle + math.pi * 2
    return angle

# -----------------------------Functions-----------------------------

def makeStartNode(x=0, y=0, level=0):
    return Node(x=x, y=y, level=level, parent_idx=None)

def makeGoalNode(x=100, y=100, level=0):
    return Node(x=x, y=y, level=level, parent_idx=None)

def makeMap() -> MapServer:
    map_server = MapServer()
    map_server.loadMapImage(f"{BASE}/empty_env.png", [0, 0], 0.01)
    return map_server

def main1():
    
    start_node = makeStartNode(x=1, y=1)
    goal_node = makeGoalNode(x=15.18, y=8.18)
    map_server = makeMap()
    rrt_planner = Planner()
    viz = Visualization()

    rrt_planner.addMapServer(map_server=map_server)
    nodes = rrt_planner.makePlan(start_node=start_node, goal_node=goal_node)
    bezier_nodes = rrt_planner.pathSmoothingBySplineMethod(nodes=nodes)
    
    
    viz.plotMap(map_server=map_server)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node, tolerance=rrt_planner.tolerance_)
    viz.plotPath(node_lists=nodes, color='y')
    viz.plotSmoothPath(bezier_nodes=bezier_nodes)

    if rrt_planner.goal_reached_:
        solution = rrt_planner.getFinalTrajectory()
        bezier_solution = rrt_planner.pathSmoothingBySplineMethod(nodes=solution)
        viz.plotPath(node_lists=solution, color='r')
        viz.plotSmoothPath(bezier_nodes=bezier_solution)
        Writer().saveTrajectoryAsCSV(nodes=nodes, file_name='full_srrt.csv')
        Writer().saveTrajectoryAsCSV(nodes=solution, file_name='srrt_trajectory.csv')

    viz.vizOn()

def main2():

    def makeWaypointNodes(start_node, goal_node):
        waypoints = [
            [3.46, 1.00],
            [3.46, 7.45],
            [7.65, 7.45],
            [7.65, 1.00],
            [12.40, 1.00],
            [12.40, 7.20],
        ]
        level = 1
        parent_idx = 0
        nodes = list()
        nodes.append(start_node)
        for waypoint in waypoints:
            waypoint_node = Node(x=waypoint[0], y=waypoint[1], level=level, parent_idx=parent_idx)
            level = level + 1
            parent_idx = parent_idx + 1
            nodes.append(waypoint_node)
        # Update goal node info.
        goal_node = Node(x=goal_node.x_, y=goal_node.y_, level=level, parent_idx=parent_idx)
        nodes.append(goal_node)
        return nodes

    start_node = makeStartNode(x=1, y=1)
    goal_node = makeGoalNode(x=15.18, y=8.18)
    map_server = makeMap()
    rrt_planner = Planner()
    viz = Visualization()

    rrt_planner.addMapServer(map_server=map_server)
    # nodes = rrt_planner.makePlan(start_node=start_node, goal_node=goal_node)
    nodes = makeWaypointNodes(start_node=start_node, goal_node=goal_node)
    bezier_nodes = rrt_planner.pathSmoothingBySplineMethod(nodes=nodes)
    
    
    viz.plotMap(map_server=map_server)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node, tolerance=rrt_planner.tolerance_)
    viz.plotPath(node_lists=nodes, color='y')
    viz.plotSmoothPath(bezier_nodes=bezier_nodes)

    if rrt_planner.goal_reached_:
        solution = rrt_planner.getFinalTrajectory()
        bezier_solution = rrt_planner.pathSmoothingBySplineMethod(nodes=solution)
        viz.plotPath(node_lists=solution, color='r')
        viz.plotSmoothPath(bezier_nodes=bezier_solution)
        Writer().saveTrajectoryAsCSV(nodes=nodes, file_name='full_srrt.csv')
        Writer().saveTrajectoryAsCSV(nodes=solution, file_name='srrt_trajectory.csv')

    viz.vizOn()

if __name__ == '__main__' :

    main2()
