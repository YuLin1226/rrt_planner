#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from bresenham import bresenham
import numpy as np
import matplotlib.pyplot as plt
from general_bicycle_model import GeneralizedBicycleModelNode, wheelInfo
import math
import cv2

class AreaCalculation:
    
    def __init__(self, size=(2000, 2000), res = 0.01, origin_offset=(10, 10)) -> None:
        """
        resolution: 1 grid for 1cm*1cm
        size: 2000 * 2000 grids
        """
        self.size_ = size
        self.res_ = res
        self.m_ = np.zeros(size, dtype=np.uint8)
        self.origin_offset_ = origin_offset

    def getArea(self, nodes, car_size=[1.5, 0.6]):
        """
        1. find vertices of the car for each node.
        2. tf vertices to matrix pos
        3. set all area to black
        4. sum up all black grids and return area value.
        """
    
        for node in nodes:
            # node = GeneralizedBicycleModelNode()
            x, y, yaw = node.x_, node.y_, node.yaw_
            # step.1
            x1 = (car_size[0] / 2)*math.cos(yaw) - (car_size[1] / 2)*math.sin(yaw) + x
            y1 = (car_size[0] / 2)*math.sin(yaw) + (car_size[1] / 2)*math.cos(yaw) + y
            x2 = (car_size[0] / 2)*math.cos(yaw) - ((-1)*(car_size[1] / 2))*math.sin(yaw) + x
            y2 = (car_size[0] / 2)*math.sin(yaw) + ((-1)*(car_size[1] / 2))*math.cos(yaw) + y
            x3 = ((-1)*(car_size[0] / 2))*math.cos(yaw) - (car_size[1] / 2)*math.sin(yaw) + x
            y3 = ((-1)*(car_size[0] / 2))*math.sin(yaw) + (car_size[1] / 2)*math.cos(yaw) + y
            x4 = ((-1)*(car_size[0] / 2))*math.cos(yaw) - ((-1)*(car_size[1] / 2))*math.sin(yaw) + x
            y4 = ((-1)*(car_size[0] / 2))*math.sin(yaw) + ((-1)*(car_size[1] / 2))*math.cos(yaw) + y
            # step.2
            x1_in_mat, y1_in_mat = self.transformCoordinateToMatrix(x1, y1)
            x2_in_mat, y2_in_mat = self.transformCoordinateToMatrix(x2, y2)
            x3_in_mat, y3_in_mat = self.transformCoordinateToMatrix(x3, y3)
            x4_in_mat, y4_in_mat = self.transformCoordinateToMatrix(x4, y4)
            # step.3
            area_points = self.drawArea([[x1_in_mat, y1_in_mat],[x2_in_mat, y2_in_mat],[x4_in_mat, y4_in_mat],[x3_in_mat, y3_in_mat]])
        
        # step.4
        area = np.sum(self.m_) / 255 * (self.res_**2)
        return area

    def drawArea(self, vertices_in_matrix:list):
        cv2.fillPoly(self.m_, [np.array(vertices_in_matrix)], 255)  # 填充白色多边形
        
    def transformCoordinateToMatrix(self, x, y):
        """
        x ~ [0, 20], unit: m
        y ~ [0, 20], unit: m
        resolution: 1 grid for 0.01m*0.01m
        """
        assert x + self.origin_offset_[0] < 20, "Out of range: X = %f"%(x + self.origin_offset_[0])
        assert x + self.origin_offset_[0] > 0, "Out of range: X = %f"%(x + self.origin_offset_[0])
        assert y + self.origin_offset_[1] < 20, "Out of range: Y = %f"%(y + self.origin_offset_[1])
        assert y + self.origin_offset_[1] > 0, "Out of range: Y = %f"%(y + self.origin_offset_[1])
        x_in_matrix = round((x + self.origin_offset_[0]) / self.res_)
        y_in_matrix = round((y + self.origin_offset_[1]) / self.res_)
        return x_in_matrix, y_in_matrix

def main():

    nodes = []
    for i in range(10):
        node = GeneralizedBicycleModelNode(wheelInfo(None, None), wheelInfo(None, None), 0, 5+i, 5+i, np.deg2rad(10*i), "crab", None)
        nodes.append(node)
    AC = AreaCalculation()
    area = AC.getArea(nodes)
    print("AREA: ", area)
    plt.show()

if __name__ == '__main__':
    main()





