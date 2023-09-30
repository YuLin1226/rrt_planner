from bresenham import bresenham
import numpy as np
import matplotlib.pyplot as plt
from general_bicycle_model import GeneralBicycleModel, GeneralizedBicycleModelNode, wheelInfo
import math

class AreaCalculation:
    
    def __init__(self) -> None:
        pass

    def getArea(self, nodes, car_size=[1.5, 0.6]):
        """
        1. find vertices of the car for each node.
        2. tf vertices to matrix pos
        3. find all area points
        4. set all area to black
        5. sum up all black grids and return area value.
        """
        vertices = []
        for node in nodes:
            node = GeneralizedBicycleModelNode()
            x, y, yaw = node.x_, node.y_, node.yaw_
            x1 = car_size[0]*math.cos(yaw) - car_size[1]*math.sin(yaw) + x
            y1 = car_size[0]*math.sin(yaw) + car_size[1]*math.cos(yaw) + y
            x2 = car_size[0]*math.cos(yaw) - ((-1)*car_size[1])*math.sin(yaw) + x
            y2 = car_size[0]*math.sin(yaw) + ((-1)*car_size[1])*math.cos(yaw) + y
            x3 = ((-1)*car_size[0])*math.cos(yaw) - car_size[1]*math.sin(yaw) + x
            y3 = ((-1)*car_size[0])*math.sin(yaw) + car_size[1]*math.cos(yaw) + y
            x4 = ((-1)*car_size[0])*math.cos(yaw) - ((-1)*car_size[1])*math.sin(yaw) + x
            y4 = ((-1)*car_size[0])*math.sin(yaw) + ((-1)*car_size[1])*math.cos(yaw) + y
            

    def findAreaPoints(self, vertices_in_matrix:list):
        """
        vertices_in_matrix: [[x1, y1], [x2, y2], [x3, y3], ...]
        assume: 
        - [x1, y1] is top-left vertex
        - [x2, y2] is top-right vertex
        - [x3, y3] is bottom-left vertex
        - [x4, y4] is bottom-right vertex
        """
        assert len(vertices_in_matrix) == 4, "Vertices length should be 4, but now %f"%(len(vertices_in_matrix))
        x1, y1 = vertices_in_matrix[0]
        x2, y2 = vertices_in_matrix[1]
        x3, y3 = vertices_in_matrix[2]
        x4, y4 = vertices_in_matrix[3]
        top_points = list(bresenham(x1, y1, x2, y2))
        left_points = list(bresenham(x1, y1, x3, y3))
        area_points = []
        for x, y in top_points:
            area_points = area_points + list(bresenham(x, y, x4, y4))
        for x, y in left_points:
            area_points = area_points + list(bresenham(x, y, x4, y4))
        return area_points

    def drawAreaToBlack(self, points, size=(2000, 2000)):
        """
        resolution: 1 grid for 1cm*1cm
        size: 2000 * 2000 grids
        """
        m = np.zeros(size)
        for p in points:
            m[p[0], p[1]] = 1
        return m

    def transformCoordinateToMatrix(self, x, y, res=0.01):
        """
        x ~ [0, 20], unit: m
        y ~ [0, 20], unit: m
        resolution: 1 grid for 0.01m*0.01m
        """
        assert x < 20, "Out of range: X = %f"%x
        assert x > 0, "Out of range: X = %f"%x
        assert y < 20, "Out of range: Y = %f"%y
        assert y > 0, "Out of range: Y = %f"%y
        x_in_matrix = round(x / res)
        y_in_matrix = round(y / res)
        return x_in_matrix, y_in_matrix







