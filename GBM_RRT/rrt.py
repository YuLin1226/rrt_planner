#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import random
import math
import copy
import numpy as np
from bresenham import bresenham
from pathlib import Path

from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import Polynomial, PolynomialMethods
from csv_writer import Writer
from viz import Visualization
from map_server import MapServer

BASE = Path(__file__).resolve().parents[0]

class RRT_CONFIGURATION:

    def __init__(self) -> None:

        self.nodes_ = list()

        self.tree_connection_dist_ = 5

        self.final_trajectory_ = []
        self.map_ = None

        self.start_node_ = None
        self.goal_node_ = None
        self.fixed_length_ = 1
        self.wheel_base_ = 1
        self.gbm_ = GeneralBicycleModel(self.wheel_base_ / 2, 0, -self.wheel_base_ / 2, 0)
        self.max_travel_speed_ = 0.5
        self.max_steer_angle_per_loop_ = math.pi / 180 * 20
        self.travel_speed_inc_rate_ = 0.2
        self.steer_angle_inc_rate_ = np.deg2rad(30)
        self.dt_ = 0.2
        self.search_area_ = [[-10,30], [-10,30]]
        self.tolerance_ = 1
        self.goal_reached_ = False
        self.iteration_nums_ = 10000

        self.wheel_max_travel_speed_ = 0.47
        self.wheel_min_travel_speed_ = 0.0
        self.wheel_max_travel_speed_inc_rate_ = 0.15
        self.wheel_min_travel_speed_inc_rate_ = -0.15
        self.wheel_max_steer_angel_ = np.deg2rad(90)
        self.wheel_min_steer_angel_ = np.deg2rad(-90)
        self.wheel_max_steer_angel_inc_rate_ = np.deg2rad(30)
        self.wheel_min_steer_angel_inc_rate_ = np.deg2rad(-30)
        self.wheel_max_steer_angel_for_ackermann_ = np.deg2rad(45)
        self.wheel_min_steer_angel_for_ackermann_ = np.deg2rad(-45)
        self.T_ = 5

class RRT:

    def __init__(self) -> None:
        
        self.to_check_collision_ = False
        self.map_server_ = None
        self.viz_ = None

        self.nodes_ = list()
        self.start_node_ = None
        self.goal_node_ = None

        # Sample Parameters
        self.sample_range_x_ = [0, 30]
        self.sample_range_y_ = [0, 30]
        self.prob_to_select_goal_as_sample_ = 50

        self.wheel_base_ = 1
        self.gbm_ = GeneralBicycleModel(self.wheel_base_ / 2, 0, -self.wheel_base_ / 2, 0)
        self.max_travel_speed_ = 0.5
        self.max_steer_angle_per_loop_ = math.pi / 180 * 20
        self.travel_speed_inc_rate_ = 0.2
        self.steer_angle_inc_rate_ = np.deg2rad(30)
        self.dt_ = 0.2
        self.tolerance_ = 2.5
        self.goal_reached_ = False
        self.iteration_nums_ = 100
        self.num_candidate_ = 5

        self.dist_weight_ = 1
        self.angle_weight_ = 0

        self.wheel_max_travel_speed_ = 0.47
        self.wheel_min_travel_speed_ = 0.0
        self.wheel_max_travel_speed_inc_rate_ = 0.15
        self.wheel_min_travel_speed_inc_rate_ = -0.15
        self.wheel_max_steer_angel_ = np.deg2rad(90)
        self.wheel_min_steer_angel_ = np.deg2rad(-90)
        self.wheel_max_steer_angel_inc_rate_ = np.deg2rad(30)
        self.wheel_min_steer_angel_inc_rate_ = np.deg2rad(-30)
        self.wheel_max_steer_angel_for_ackermann_ = np.deg2rad(45)
        self.wheel_min_steer_angel_for_ackermann_ = np.deg2rad(-45)
        self.T_ = 5

    def updateConfiguration(self, config):
        pass

    def addViz(self, viz:Visualization):
        self.viz_ = viz

    def addMapServer(self, map_server:MapServer):
        self.map_server_ = map_server
        # if we have a map_server, we need to do collision check.
        self.to_check_collision_ = True

    def makePlan(self, start_node:GeneralizedBicycleModelNode, goal_node:GeneralizedBicycleModelNode):

        self.start_node_ = start_node
        self.goal_node_ = goal_node
        # add start node to lists
        self.nodes_.append(self.start_node_)

        for i in range(self.iteration_nums_):

            # Step 1 : sample
            sample = self.sample(range_x=self.sample_range_x_, range_y=self.sample_range_y_, prob_to_select_goal_as_sample=self.prob_to_select_goal_as_sample_)
            # Step 2 : find nearest node
            nearest_node_idx = self.findNearestNodeIndex(sample=sample)
            # Step 3 : node expansion
            self.nodeExpand(sample=sample, nearest_node_idx=nearest_node_idx)
            
            if self.checkGoalReached():
                print("Goal Reached.")
                self.goal_reached_ = True
                break

        return self.nodes_
    
    def sample(self, range_x:list[float], range_y:list[float], prob_to_select_goal_as_sample=50):

        if random.randint(0, 100) > prob_to_select_goal_as_sample:
            sample = [random.uniform(range_x[0], range_x[1]), random.uniform(range_y[0], range_y[1])]
        else:
            sample = [self.goal_node_.x_, self.goal_node_.y_]
        return sample
    
    def findNearestNodeIndex(self, sample:list[float]):

        dist_list = [(node.x_ - sample[0])**2 + (node.y_ - sample[1])**2 for node in self.nodes_]
        idx = dist_list.index(min(dist_list))
        return idx
    
    def nodeExpand(self, sample, nearest_node_idx):

        def getNodeType(idx) -> str:
            node = self.nodes_[idx]
            return node.motion_mode_

        def selectBestNode(sample, candidates:list[GeneralizedBicycleModelNode]) -> GeneralizedBicycleModelNode:

            # What is the best node?
            # 1. Will not collide with obstacles.
            # 2. Minimal cost.

            def checkNodeCollision(current_node):

                def checkCenterPostionCollision(x, y):
                    x_grid, y_grid = self.map_server_.transformPositionToMapGrid(x, y)
                    return self.map_server_.checkCollision(x_grid, y_grid)

                def checkVehicleGeometryCollision(x, y, yaw, length=1.5, width=0.6):
                    x1 = (length / 2)*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
                    y1 = (length / 2)*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
                    x2 = ((-1)*(length / 2))*math.cos(yaw) - (width / 2)*math.sin(yaw) + x
                    y2 = ((-1)*(length / 2))*math.sin(yaw) + (width / 2)*math.cos(yaw) + y
                    x3 = ((-1)*(length / 2))*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
                    y3 = ((-1)*(length / 2))*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
                    x4 = (length / 2)*math.cos(yaw) - ((-1)*(width / 2))*math.sin(yaw) + x
                    y4 = (length / 2)*math.sin(yaw) + ((-1)*(width / 2))*math.cos(yaw) + y
                    
                    x1_grid, y1_grid = self.map_server_.transformPositionToMapGrid(x1, y1)
                    x2_grid, y2_grid = self.map_server_.transformPositionToMapGrid(x2, y2)
                    x3_grid, y3_grid = self.map_server_.transformPositionToMapGrid(x3, y3)
                    x4_grid, y4_grid = self.map_server_.transformPositionToMapGrid(x4, y4)
                    
                    contour = []
                    contour = contour + list(bresenham(x1_grid, y1_grid, x2_grid, y2_grid))
                    contour = contour + list(bresenham(x2_grid, y2_grid, x3_grid, y3_grid))
                    contour = contour + list(bresenham(x3_grid, y3_grid, x4_grid, y4_grid))
                    contour = contour + list(bresenham(x4_grid, y4_grid, x1_grid, y1_grid))
                    for x_grid, y_grid in contour:
                        if self.map_server_.checkCollision(x_grid, y_grid):
                            return True
                    return False
                    
                def getTraversedPoses(from_node:GeneralizedBicycleModelNode, to_node:GeneralizedBicycleModelNode, num_interval=20):
                    x, y, yaw = from_node.x_, from_node.y_, from_node.yaw_
                    half_T = self.T_ / 2
                    ts = np.linspace(0, half_T, 20) 
                    dt = np.average(np.diff(ts))
                    xs = [x]
                    ys = [y]
                    yaws = [yaw]
                    for i in range(2):
                        for t in ts:
                            front_wheel_travel_poly = to_node.front_wheel_.travel_polynomials_[i]
                            front_wheel_steer_poly = to_node.front_wheel_.steer_polynomials_[i]
                            rear_wheel_travel_poly = to_node.rear_wheel_.travel_polynomials_[i]
                            rear_wheel_steer_poly = to_node.rear_wheel_.steer_polynomials_[i]
                            front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
                            front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
                            rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
                            rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_
                            vx = 0.5 * (front_speed * math.cos(front_steer) + rear_speed*math.cos(rear_steer))
                            vy = 0.5 * (front_speed * math.sin(front_steer) + rear_speed*math.sin(rear_steer))
                            w = (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
                            x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
                            y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
                            yaw = yaw + w * dt
                            xs.append(x)
                            ys.append(y)
                            yaws.append(yaw)
                    return xs, ys, yaws

                last_node = self.nodes_[current_node.parent_idx_]
                # step1 看current_node中心點是否黑色區域
                if checkCenterPostionCollision(current_node.x_, current_node.y_):
                    return True
                # step2 看current_node車輪廓是否黑色區域（利用Bresenham方法）
                if checkVehicleGeometryCollision(current_node.x_, current_node.y_, current_node.yaw_):
                    return True
                
                # step3 看插值點中心是否黑色區域＆車輪廓是否黑色區域（插值點數量不用太多）
                xs, ys, yaws = getTraversedPoses(last_node, current_node)
                for x, y, yaw in zip(xs, ys, yaws):
                    if checkCenterPostionCollision(x, y):
                        return True
                    if checkVehicleGeometryCollision(x, y, yaw):
                        return True
                return False

            def transformAngleTo2PiRange(angle):
                if angle < 0:
                    return angle + math.pi * 2
                return angle

            def computeCost(sample, node:GeneralizedBicycleModelNode, dist_weight, angle_weight):
                dist_cost = (node.x_ - sample[0])**2 + (node.y_ - sample[1])**2
                path_yaw = math.atan2(node.y_ - sample[1], node.x_ - sample[0])
                angle_cost = abs(transformAngleTo2PiRange(path_yaw) - transformAngleTo2PiRange(node.yaw_))
                cost = dist_cost*dist_weight + angle_cost*angle_weight
                return cost

            cost = None
            best_node = None
            for node in candidates:

                if self.map_server_ is not None and checkNodeCollision(node):
                    continue
                    
                tmp_cost = computeCost(sample=sample, node=node, dist_weight=self.dist_weight_, angle_weight=self.angle_weight_)
                if cost is None:
                    cost = tmp_cost
                    best_node = node
                    continue
                if tmp_cost < cost:
                    cost = tmp_cost
                    best_node = node

            return best_node
        
        last_node_type = getNodeType(nearest_node_idx)

        if last_node_type == "crab":
            # There are 2 options, the first is to check whether the robot can switch to other modes, and the second is to keep the crab mode.
            can_switch_to_ackermann, crab_to_ackermann_node = self.makeSwitchNodeFromCrabToAckermann(last_node_idx=nearest_node_idx)
            can_switch_to_differential, crab_to_differential_node = self.makeSwitchNodeFromCrabToDifferential(last_node_idx=nearest_node_idx)
            candidates = self.makeCrabNodeCandidates(last_node_idx=nearest_node_idx)
            if can_switch_to_ackermann:
                candidates.append(crab_to_ackermann_node)
            if can_switch_to_differential:
                candidates.append(crab_to_differential_node)
            new_node = selectBestNode(sample=sample, candidates=candidates)
        
        elif last_node_type == "ackermann":
            # There are 2 options, the first is to check whether the robot can switch to other modes, and the second is to keep the ackermann mode.
            can_switch_to_crab, ackermann_to_crab_node = self.makeSwitchNodeFromAckermannToCrab(last_node_idx=nearest_node_idx)
            candidates = self.makeAckermannSteeringNodeCandidates(last_node_idx=nearest_node_idx)
            if can_switch_to_crab:
                candidates.append(ackermann_to_crab_node)
            new_node = selectBestNode(sample=sample, candidates=candidates)

        elif last_node_type == "differential":
            # There are 2 options, the first is to check whether the robot can switch to other modes, and the second is to keep the differential mode.
            can_switch_to_crab, differential_to_crab_node = self.makeSwitchNodeFromDifferentialToCrab(last_node_idx=nearest_node_idx)
            candidates = self.makeDifferentialNodeCandidates(last_node_idx=nearest_node_idx)
            if can_switch_to_crab:
                candidates.append(differential_to_crab_node)
            new_node = selectBestNode(sample=sample, candidates=candidates)

        elif last_node_type == "crab/ackermann":
            # There are 2 options for node expansion, which are crab & ackermann mode.
            crab_candidates = self.makeCrabNodeCandidates(last_node_idx=nearest_node_idx)
            ackermann_candidates = self.makeAckermannSteeringNodeCandidates(last_node_idx=nearest_node_idx)
            candidates = crab_candidates + ackermann_candidates
            new_node = selectBestNode(sample=sample, candidates=candidates)
            
        elif last_node_type == "crab/differential":
            # There are 2 options for node expansion, which are crab & differential mode.
            crab_candidates = self.makeCrabNodeCandidates(last_node_idx=nearest_node_idx)
            differential_candidates = self.makeDifferentialNodeCandidates(last_node_idx=nearest_node_idx)
            candidates = crab_candidates + differential_candidates
            new_node = selectBestNode(sample=sample, candidates=candidates)

        elif last_node_type == "ackermann/crab":
            # There are 2 options for node expansion, which are crab & ackermann mode.
            crab_candidates = self.makeCrabNodeCandidates(last_node_idx=nearest_node_idx)
            ackermann_candidates = self.makeAckermannSteeringNodeCandidates(last_node_idx=nearest_node_idx)
            candidates = crab_candidates + ackermann_candidates
            new_node = selectBestNode(sample=sample, candidates=candidates)

        elif last_node_type == "differential/crab":
            # There are 2 options for node expansion, which are crab & differential mode.
            crab_candidates = self.makeCrabNodeCandidates(last_node_idx=nearest_node_idx)
            differential_candidates = self.makeDifferentialNodeCandidates(last_node_idx=nearest_node_idx)
            candidates = crab_candidates + differential_candidates
            new_node = selectBestNode(sample=sample, candidates=candidates)

        else:
            # this should be the first node from two sets, so just randomly select one mode.
            random_mode = random.choice(["crab", "ackermann", "differential"])
            if random_mode == "crab":
                candidates = self.makeCrabNodeCandidates(last_node_idx=nearest_node_idx)
                new_node = selectBestNode(sample=sample, candidates=candidates)
            if random_mode == "ackermann":
                candidates = self.makeAckermannSteeringNodeCandidates(last_node_idx=nearest_node_idx)
                new_node = selectBestNode(sample=sample, candidates=candidates)
            if random_mode == "differential":
                candidates = self.makeDifferentialNodeCandidates(last_node_idx=nearest_node_idx)
                new_node = selectBestNode(sample=sample, candidates=candidates)
        
        if new_node is not None:
            self.nodes_.append(new_node)
        
        if self.viz_ is not None:
            self.viz_.showAnimation(sample=sample, candidates=candidates, node_lists=self.nodes_, start_node=self.start_node_, goal_node=self.goal_node_)
        
    def makeCrabNodeCandidates(self, last_node_idx) -> list[GeneralizedBicycleModelNode]:

        last_node = self.nodes_[last_node_idx]
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_travel = False
        negative_equivalence_for_steer = False
        # Check crab condition: vf=vr, sf=sr (as well as dv, ds)
        v_check, vf, vr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert v_check, "Crab - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert dv_check, "Crab - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert s_check, "Crab - steer error: %f != %f"%(sf, sr)
        ds_check, dsf, dsr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert ds_check, "Crab - steer derivative error: %f != %f"%(dsf, dsr)


        travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )

        steer_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_,
            f_min=self.wheel_min_steer_angel_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )

        crab_node_candidates = []
        for travel_polynomials in travel_polynomials_candidates:
            for steer_polynomials in steer_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                
                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
            
                crab_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="crab", parent_idx=last_node_idx)
                
                crab_node_candidates.append(crab_node)
        
        return crab_node_candidates

    def makeCrabMotionNode(self, last_node_idx) -> GeneralizedBicycleModelNode:
        
        last_node = self.nodes_[last_node_idx]
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_travel = False
        negative_equivalence_for_steer = False
        # Check crab condition: vf=vr, sf=sr (as well as dv, ds)
        v_check, vf, vr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert v_check, "Crab - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert dv_check, "Crab - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert s_check, "Crab - steer error: %f != %f"%(sf, sr)
        ds_check, dsf, dsr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert ds_check, "Crab - steer derivative error: %f != %f"%(dsf, dsr)

        # make wheel polynomials
        travel_polynomials = PolynomialMethods.makePolynomials(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_
        )

        steer_polynomials = PolynomialMethods.makePolynomials(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_,
            f_min=self.wheel_min_steer_angel_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_
        )

        front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="crab", parent_idx=last_node_idx)
        
        return new_node
    
    def makeDifferentialNodeCandidates(self, last_node_idx) -> list[GeneralizedBicycleModelNode]:
        
        def makeInitNode(init_node:GeneralizedBicycleModelNode):
            travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
            steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(90))]
            front_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            rear_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            return GeneralizedBicycleModelNode(
                front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=init_node.time_stamp_,
                x=init_node.x_, y=init_node.y_, yaw=init_node.yaw_, motion_mode="None", parent_idx=None)

        def generateDifferentialSteerPolynomial(poly:Polynomial, half_T):
            cn = PolynomialMethods.computeCn(poly.a_, poly.b_, poly.c_, half_T)
            bn = PolynomialMethods.computeBn(poly.a_, poly.b_, half_T)
            an = 0
            return Polynomial(an, bn, cn)

        last_node = self.nodes_[last_node_idx]
        # We need this, 
        # cuz the init wheel_infos of start_node & goal_node are not suitable for differential mode.
        if last_node_idx == 0:
            last_node = makeInitNode(last_node)
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_steer = False
        # check diff condition (sf = sr = 90 deg, dsf = dsr = 0)
        s_check, s, _ = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        s_check, s, _ = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        
        # make wheel polynomials
        front_travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )
        rear_travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.rear_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.rear_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.rear_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )

        differential_steer_polynomial = generateDifferentialSteerPolynomial(last_node.front_wheel_.steer_polynomials_[-1], self.T_ / 2)
        differential_steer_polynomials = [differential_steer_polynomial, differential_steer_polynomial]

        differential_node_candidates = []
        for front_travel_polynomials in front_travel_polynomials_candidates:
            for rear_travel_polynomials in rear_travel_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
            
                differential_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="differential", parent_idx=last_node_idx)
                
                differential_node_candidates.append(differential_node)
        return differential_node_candidates

    def makeDifferentialMotionNode(self, last_node_idx) -> GeneralizedBicycleModelNode:
        
        def makeInitNode(init_node:GeneralizedBicycleModelNode):
            travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
            steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(90))]
            front_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            rear_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            return GeneralizedBicycleModelNode(
                front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=init_node.time_stamp_,
                x=init_node.x_, y=init_node.y_, yaw=init_node.yaw_, motion_mode="None", parent_idx=None)

        def generateDifferentialSteerPolynomial(poly:Polynomial, half_T):
            cn = PolynomialMethods.computeCn(poly.a_, poly.b_, poly.c_, half_T)
            bn = PolynomialMethods.computeBn(poly.a_, poly.b_, half_T)
            an = 0
            return Polynomial(an, bn, cn)

        last_node = self.nodes_[last_node_idx]
        # We need this, 
        # cuz the init wheel_infos of start_node & goal_node are not suitable for differential mode.
        if last_node_idx == 0:
            last_node = makeInitNode(last_node)
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_steer = False
        # check diff condition (sf = sr = 90 deg, dsf = dsr = 0)
        s_check, s, _ = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        s_check, s, _ = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        
        # make wheel polynomials
        front_travel_polynomials = PolynomialMethods.makePolynomials(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_
        )
        rear_travel_polynomials = PolynomialMethods.makePolynomials(
            a0=last_node.rear_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.rear_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.rear_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_
        )

        differential_steer_polynomial = generateDifferentialSteerPolynomial(last_node.front_wheel_.steer_polynomials_[-1], self.T_ / 2)
        differential_steer_polynomials = [differential_steer_polynomial, differential_steer_polynomial]
        front_wheel = wheelInfo(travel_polynomials=front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="differential", parent_idx=last_node_idx)
        
        return new_node

    def makeAckermannSteeringNodeCandidates(self, last_node_idx) -> list[GeneralizedBicycleModelNode]:
        
        last_node = self.nodes_[last_node_idx]
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_travel = False
        negative_equivalence_for_steer = True
        # Check ackermann condition: vf=vr, sf=-sr (as well as dv, ds)
        v_check, vf, vr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert v_check, "Ackermann - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert dv_check, "Ackermann - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert s_check, "Ackermann - steer error: %f != %f"%(sf, -sr)
        ds_check, dsf, dsr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert ds_check, "Ackermann - steer derivative error: %f != %f"%(dsf, -dsr)

        # make wheel polynomials
        
        travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )
        steer_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_for_ackermann_,
            f_min=self.wheel_min_steer_angel_for_ackermann_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_,
            num_candidate=self.num_candidate_
        )

        ackermann_node_candidates = []
        for travel_polynomials in travel_polynomials_candidates:
            for steer_polynomials in steer_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                negative_steer_polynomials = PolynomialMethods.negativePolynomials(steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=negative_steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
                
                ackermann_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="ackermann", parent_idx=last_node_idx)
                
                ackermann_node_candidates.append(ackermann_node)
        
        return ackermann_node_candidates
    
    def makeAckermannSteeringMotionNode(self, last_node_idx) -> GeneralizedBicycleModelNode:
        
        last_node = self.nodes_[last_node_idx]
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_travel = False
        negative_equivalence_for_steer = True
        # Check ackermann condition: vf=vr, sf=-sr (as well as dv, ds)
        v_check, vf, vr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert v_check, "Ackermann - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert dv_check, "Ackermann - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert s_check, "Ackermann - steer error: %f != %f"%(sf, -sr)
        ds_check, dsf, dsr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert ds_check, "Ackermann - steer derivative error: %f != %f"%(dsf, -dsr)

        # make wheel polynomials
        
        travel_polynomials = PolynomialMethods.makePolynomials(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_
        )
        steer_polynomials = PolynomialMethods.makePolynomials(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_for_ackermann_,
            f_min=self.wheel_min_steer_angel_for_ackermann_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_
        )
        front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
        negative_steer_polynomials = PolynomialMethods.negativePolynomials(steer_polynomials)
        rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=negative_steer_polynomials)

        # get next_node's pose
        x, y, yaw = self.computeNextNodePose(
            last_x=last_node.x_, 
            last_y=last_node.y_, 
            last_yaw=last_node.yaw_, 
            front_wheel=front_wheel, 
            rear_wheel=rear_wheel, 
            T=self.T_)
        
        # make new_node
        new_node = GeneralizedBicycleModelNode(
            front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
            x=x, y=y, yaw=yaw, motion_mode="ackermann", parent_idx=last_node_idx)
        
        return new_node
    
    def makeSwitchNodeFromCrabToAckermann(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]

        # check if possible to switch to ackermann: Whether can "steer_f" and "steer_r" be 0 within a period T.
        target_steer = np.deg2rad(0)
        is_switch_to_ackermann_successful = PolynomialMethods.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=target_steer, 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_ackermann_successful:
            new_steer_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_steer, 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            new_travel_polynomials = PolynomialMethods.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_)
            front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="crab/ackermann", parent_idx=last_node_idx)
            
            return is_switch_to_ackermann_successful, new_node
        
        return False, last_node
    
    def makeSwitchNodeFromCrabToDifferential(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]

        # check if possible to switch to diff: whether can "steer_f" and "steer_r" be pi/2 within a period T.
        target_steer = np.deg2rad(90)
        is_switch_to_differential_successful = PolynomialMethods.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=target_steer, 
            f_max=self.wheel_max_steer_angel_, 
            f_min=self.wheel_min_steer_angel_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_differential_successful:
            new_steer_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_steer, 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            new_travel_polynomials = PolynomialMethods.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_)
            front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="crab/differential", parent_idx=last_node_idx)

            return is_switch_to_differential_successful, new_node
        
        return False, last_node
    
    def makeSwitchNodeFromAckermannToCrab(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        # check if possible to switch to crab: whether can "steer_f" and "steer_r" be 0 within a period T.
        target_steer = np.deg2rad(0)
        is_switch_to_crab_successful = PolynomialMethods.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=target_steer, 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_crab_successful:
            new_steer_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_steer, 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            new_travel_polynomials = PolynomialMethods.makePolynomials(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_)
            front_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=new_steer_polynomials)
            negative_steer_polynomials = PolynomialMethods.negativePolynomials(new_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_travel_polynomials, steer_polynomials=negative_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="ackermann/crab", parent_idx=last_node_idx)

            return is_switch_to_crab_successful, new_node

        return False, last_node

    def makeSwitchNodeFromDifferentialToCrab(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        front_travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        rear_travel_poly_2 = last_node.rear_wheel_.travel_polynomials_[-1]
        # check if possible to switch to crab: whether can "vf" and "vr" be (vf + vr) / 2 within a period T.
        vf = PolynomialMethods.computeValueAtSpecifiedTime(front_travel_poly_2, self.T_/2)    
        vr = PolynomialMethods.computeValueAtSpecifiedTime(rear_travel_poly_2, self.T_/2)    
        target_v = (vf + vr) / 2

        flag_1 = PolynomialMethods.canConvergeToValue(
            polynomial=front_travel_poly_2, 
            value=target_v, 
            f_max=self.wheel_max_travel_speed_, 
            f_min=self.wheel_min_travel_speed_, 
            df_max=self.wheel_max_travel_speed_inc_rate_, 
            df_min=self.wheel_min_travel_speed_inc_rate_, 
            T=self.T_)
        flag_2 = PolynomialMethods.canConvergeToValue(
            polynomial=front_travel_poly_2, 
            value=target_v, 
            f_max=self.wheel_max_travel_speed_, 
            f_min=self.wheel_min_travel_speed_, 
            df_max=self.wheel_max_travel_speed_inc_rate_, 
            df_min=self.wheel_min_travel_speed_inc_rate_, 
            T=self.T_)
        is_switch_to_crab_successful = flag_1 & flag_2
        if is_switch_to_crab_successful:
            new_front_travel_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_v, 
                last_an=front_travel_poly_2.a_, 
                last_bn=front_travel_poly_2.b_, 
                last_cn=front_travel_poly_2.c_, 
                T=self.T_)
            new_rear_travel_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_v, 
                last_an=rear_travel_poly_2.a_, 
                last_bn=rear_travel_poly_2.b_, 
                last_cn=rear_travel_poly_2.c_, 
                T=self.T_)
            differential_steer_polynomials = [Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_), Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_)]
            front_wheel = wheelInfo(travel_polynomials=new_front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="differential/crab", parent_idx=last_node_idx)

            return is_switch_to_crab_successful, new_node

        return False, last_node

    def computeNextNodePose(self, last_x:float, last_y:float, last_yaw:float, front_wheel:wheelInfo, rear_wheel:wheelInfo, T:float, num_interval=100):
        # Should we change this method to static one?
        "A node has 2 polynomial sets."
        x, y, yaw = last_x, last_y, last_yaw
        half_T = T / 2
        ts = np.linspace(0, half_T, num_interval) 
        dt = np.average(np.diff(ts))
        for i in range(2):
            for t in ts:
                front_wheel_travel_poly = front_wheel.travel_polynomials_[i]
                front_wheel_steer_poly = front_wheel.steer_polynomials_[i]
                rear_wheel_travel_poly = rear_wheel.travel_polynomials_[i]
                rear_wheel_steer_poly = rear_wheel.steer_polynomials_[i]
                front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
                front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
                rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
                rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_
                vx = 0.5 * (front_speed * math.cos(front_steer) + rear_speed*math.cos(rear_steer))
                vy = 0.5 * (front_speed * math.sin(front_steer) + rear_speed*math.sin(rear_steer))
                w = (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
                x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
                y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
                yaw = yaw + w * dt
        return x, y, yaw
    
    def checkGoalReached(self):

        node = self.nodes_[-1]
        dist = (node.x_ - self.goal_node_.x_)**2 + (node.y_ - self.goal_node_.y_)**2
        return dist <= self.tolerance_**2
    
# -----------------------------Functions-----------------------------

def makeStartNode(x=1, y=1, yaw=0) -> GeneralizedBicycleModelNode:
    
    front_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    front_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    front_wheel_info = wheelInfo(travel_polynomials=front_wheel_travel_polynomials, steer_polynomials=front_wheel_steer_polynomials)
    rear_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    rear_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    rear_wheel_info = wheelInfo(travel_polynomials=rear_wheel_travel_polynomials, steer_polynomials=rear_wheel_steer_polynomials)
    time_stamp = 0
    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None", parent_idx=None)

def makeGoalNode(x=15.18, y=8.18, yaw=0) -> GeneralizedBicycleModelNode:
    
    front_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    front_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    front_wheel_info = wheelInfo(travel_polynomials=front_wheel_travel_polynomials, steer_polynomials=front_wheel_steer_polynomials)
    rear_wheel_travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
    rear_wheel_steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(0))]
    rear_wheel_info = wheelInfo(travel_polynomials=rear_wheel_travel_polynomials, steer_polynomials=rear_wheel_steer_polynomials)
    time_stamp = 0
    return GeneralizedBicycleModelNode(
        front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp,
        x=x, y=y, yaw=yaw, motion_mode="None", parent_idx=None)

def makeMap() -> MapServer:
    map_server = MapServer()
    map_server.loadMapImage(f"{BASE}/map.png", [0, 0], 0.01)
    return map_server

def main1():
    p = RRT()
    viz = Visualization()
    w = Writer()

    # map_server = makeMap()
    # p.addMapServer(map_server)
    p.addViz(viz=viz)

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    # viz.plotMap(map_server)

    nodes = p.makePlan(start_node=start_node, goal_node=goal_node)
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)
    viz.plotPath(nodes)
    viz.vizOn()

if __name__ == '__main__' :

    main1()   
