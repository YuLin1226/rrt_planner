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
    pass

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
    viz = Visualization()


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
    viz.plotPath(nodes)
    
    planned_trajectory = generateRRTNodesFromCSV(file_name=file_name+".csv")
    viz.plotVehicle(node_lists=planned_trajectory, length=1.0, width=0.6)
    viz.markAnswerNodes(node_lists=planned_trajectory)
    viz.vizOn()