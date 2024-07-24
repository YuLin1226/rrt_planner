#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import random
import math
import copy
import numpy as np
from pathlib import Path
import cv2
import csv

from general_bicycle_model import GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import Polynomial
from viz import Visualization
from map_server import MapServer

BASE = Path(__file__).resolve().parents[0]


def generateRRTNodesFromCSV(file_name:str) -> list[GeneralizedBicycleModelNode]:

    def retrieveNodesFromCSV(file_name:str):
        node_lists = []
        with open(file_name, newline='') as csvfile:
            rows = csv.reader(csvfile)
            skip_first = True
            for row in rows:
                if skip_first:
                    skip_first = False
                    continue
                node = []
                for i, element in enumerate(row):    
                    if i == 4:
                        # node[4] is mode type, which is a string.
                        node.append(element)
                    elif i == 5:
                        # node[5] is parent index, which is a integer.
                        node.append(int(element))
                    else:
                        node.append(float(element))
                node_lists.append(node)
        return node_lists

    def makeNode(x, y, yaw, time_stamp, mode, parent_idx,
                 front_wheel_speed_poly_1, front_wheel_speed_poly_2,
                 front_wheel_steer_poly_1, front_wheel_steer_poly_2,
                 rear_wheel_speed_poly_1, rear_wheel_speed_poly_2,
                 rear_wheel_steer_poly_1, rear_wheel_steer_poly_2)->GeneralizedBicycleModelNode:
        front_wheel_info = wheelInfo(travel_polynomials=[Polynomial(front_wheel_speed_poly_1[0], front_wheel_speed_poly_1[1], front_wheel_speed_poly_1[2]), Polynomial(front_wheel_speed_poly_2[0], front_wheel_speed_poly_2[1], front_wheel_speed_poly_2[2])],
                                     steer_polynomials=[Polynomial(front_wheel_steer_poly_1[0], front_wheel_steer_poly_1[1], front_wheel_steer_poly_1[2]), Polynomial(front_wheel_steer_poly_2[0], front_wheel_steer_poly_2[1], front_wheel_steer_poly_2[2])])
        rear_wheel_info = wheelInfo(travel_polynomials=[Polynomial(rear_wheel_speed_poly_1[0], rear_wheel_speed_poly_1[1], rear_wheel_speed_poly_1[2]), Polynomial(rear_wheel_speed_poly_2[0], rear_wheel_speed_poly_2[1], rear_wheel_speed_poly_2[2])],
                                     steer_polynomials=[Polynomial(rear_wheel_steer_poly_1[0], rear_wheel_steer_poly_1[1], rear_wheel_steer_poly_1[2]), Polynomial(rear_wheel_steer_poly_2[0], rear_wheel_steer_poly_2[1], rear_wheel_steer_poly_2[2])])
        return GeneralizedBicycleModelNode(front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=time_stamp, x=x, y=y, yaw=yaw, motion_mode=mode, parent_idx=parent_idx)
    
    nodes_list = retrieveNodesFromCSV(file_name=file_name)
    gbm_lists = list()
    for node in nodes_list:
        gbm_node = makeNode(
            x=node[0], y=node[1], yaw=node[2], time_stamp=node[3], mode=node[4], parent_idx=node[5],
            front_wheel_speed_poly_1=[node[6], node[7], node[8]],
            front_wheel_speed_poly_2=[node[9], node[10], node[11]],
            front_wheel_steer_poly_1=[node[12], node[13], node[14]],
            front_wheel_steer_poly_2=[node[15], node[16], node[17]],
            rear_wheel_speed_poly_1=[node[18], node[19], node[20]],
            rear_wheel_speed_poly_2=[node[21], node[22], node[23]],
            rear_wheel_steer_poly_1=[node[24], node[25], node[26]],
            rear_wheel_steer_poly_2=[node[27], node[28], node[29]],
        )
        gbm_lists.append(gbm_node)
    return gbm_lists

def getPlannedPath(nodes:list[GeneralizedBicycleModelNode]):

    node = nodes[-1]
    parent_idx = node.parent_idx_
    
    planned_path = list()

    while not parent_idx == 0:
        planned_path.append(node)
        node = nodes[parent_idx]
        parent_idx = node.parent_idx_
    
    # append start node
    planned_path.append(node)
    planned_path.reverse()

    for i, node in enumerate(planned_path):
        planned_path[i].parent_idx_ = i-1
        
    return planned_path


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

def makeMap(file_name:str) -> MapServer:
    map_server = MapServer()
    map_server.loadMapImage(file_name=f"{BASE}/"+file_name+".png", offset=[0, 0], resolution=0.01)
    return map_server

def main():
    file_name = "cluttered_env"
    # file_name = "narrow_passage"
    viz = Visualization()

    def printParam(nodes:list[GeneralizedBicycleModelNode]):

        for i, n in enumerate(nodes):

            # print(i, n.motion_mode_)
            motion_mode = n.motion_mode_

            if motion_mode == "crab":
                motion_mode = 'Crab'
            if motion_mode == "differenital":
                motion_mode = 'DifferentialDrive'
            if motion_mode == "ackermann":
                motion_mode = 'Tangential'
            if motion_mode == "crab/ackermann":
                motion_mode = 'Crab/Tangential'
            if motion_mode == "ackermann/crab":
                motion_mode = 'Crab/Tangential'

            tfa0, tfb0, tfc0, tfa1, tfb1, tfc1 = n.front_wheel_.steer_polynomials_[0].a_, n.front_wheel_.steer_polynomials_[0].b_, n.front_wheel_.steer_polynomials_[0].c_, n.front_wheel_.steer_polynomials_[1].a_, n.front_wheel_.steer_polynomials_[1].b_, n.front_wheel_.steer_polynomials_[1].c_

            tra0, trb0, trc0, tra1, trb1, trc1 = n.rear_wheel_.steer_polynomials_[0].a_, n.rear_wheel_.steer_polynomials_[0].b_, n.rear_wheel_.steer_polynomials_[0].c_, n.rear_wheel_.steer_polynomials_[1].a_, n.rear_wheel_.steer_polynomials_[1].b_, n.rear_wheel_.steer_polynomials_[1].c_

            vfa0, vfb0, vfc0, vfa1, vfb1, vfc1 = n.front_wheel_.travel_polynomials_[0].a_, n.front_wheel_.travel_polynomials_[0].b_, n.front_wheel_.travel_polynomials_[0].c_, n.front_wheel_.travel_polynomials_[1].a_, n.front_wheel_.travel_polynomials_[1].b_, n.front_wheel_.travel_polynomials_[1].c_

            vra0, vrb0, vrc0, vra1, vrb1, vrc1 = n.rear_wheel_.travel_polynomials_[0].a_, n.rear_wheel_.travel_polynomials_[0].b_, n.rear_wheel_.travel_polynomials_[0].c_, n.rear_wheel_.travel_polynomials_[1].a_, n.rear_wheel_.travel_polynomials_[1].b_, n.rear_wheel_.travel_polynomials_[1].c_
            # print("\\hline")
            # print("%i("%i+motion_mode+")&\\makecell{(%f,%f,%f) \\\\(%f,%f,%f)}&\\makecell{(%f,%f,%f) \\\\(%f,%f,%f)}&\\makecell{(%f,%f,%f) \\\\(%f,%f,%f)}&\\makecell{(%f,%f,%f) \\\\(%f,%f,%f)}\\\\"%(tfa0, tfb0, tfc0, tfa1, tfb1, tfc1, tra0, trb0, trc0, tra1, trb1, trc1, vfa0, vfb0, vfc0, vfa1, vfb1, vfc1, vra0, vrb0, vrc0, vra1, vrb1, vrc1))

            print(i, motion_mode, (i+1)*2)
            

            

    viz.num_interval_ = 30
    viz.pause_period_ = 0.1
    viz.T_ = 2

    start_node = makeStartNode()
    goal_node = makeGoalNode()
    map_server = makeMap(file_name=file_name)
    viz.addMapServer(map_server=map_server)

    viz.plotMap()
    viz.plotStartAndGoalPoints(start_node=start_node, goal_node=goal_node)

    nodes = generateRRTNodesFromCSV(file_name="full_nodes_"+file_name+".csv")
    # viz.plotPath(nodes)
    
    path = getPlannedPath(nodes = nodes)
    # viz.plotPath(path)
    # viz.plotVehicle(node_lists=path, length=1.0, width=0.6)
    # viz.markAnswerNodes(node_lists=path)
    # printParam(nodes=path)
    viz.vizVehicleAnimation(node_lists=path)
    viz.vizOn()

if __name__ == '__main__':
    main()