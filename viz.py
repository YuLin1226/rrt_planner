#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class Viz:

    def plotVehicle(self, xs:list[float], ys:list[float], yaws:list[float]):
        # this is a basic method.
        fig = plt.gcf()
        ax = fig.gca()
        ax.plot(xs, ys, 'r-')

    def setTitle(self, title='title'):
        fig = plt.gcf()
        ax = fig.gca()
        ax.set_title(title)

    def vizOn(self):
        plt.show()

class CircleShapedViz(Viz):

    def __init__(self, circle_radius, color='green') -> None:
        super().__init__()
        self.circle_radius_ = circle_radius
        self.color_ = color

    def plotVehicle(self, xs: list[float], ys: list[float], yaws: list[float]):
        fig = plt.gcf()
        ax = fig.gca()
        for x, y in zip(xs, ys):
            circle = patches.Circle((x, y), self.circle_radius_, color=self.color_)
            ax.add_patch(circle)
        return super().plotVehicle(xs, ys, yaws)
    
class TangentialViz(Viz):

    def __init__(self, length, width, color='blue') -> None:
        super().__init__()
        self.length_ = length
        self.width_ = width
        self.color_ = color

    def plotVehicle(self, xs: list[float], ys: list[float], yaws: list[float]):

        def makePolygon(center_x, center_y, yaw, half_length, half_width, color):
            x1 = center_x - half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = center_y - half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = center_x + half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = center_y + half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = center_x + half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = center_y + half_length * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = center_x - half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = center_y - half_length * math.sin(yaw) + half_width * math.cos(yaw)
            polygon = patches.Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], closed=True, edgecolor=color, facecolor=(1, 1, 1, 0))
            return polygon

        fig = plt.gcf()
        ax = fig.gca()
        for x, y, yaw in zip(xs, ys, yaws):
            polygon = makePolygon(center_x=x, center_y=y, yaw=yaw, half_length=self.length_/2, half_width=self.width_/2, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)

class CarlikeViz(Viz):

    def __init__(self, length, width, wheel_base, color='yellow') -> None:
        super().__init__()
        self.length_ = length
        self.width_ = width
        self.color_ = color
        self.wheel_base_ = wheel_base

    def plotVehicle(self, xs: list[float], ys: list[float], yaws: list[float]):

        def makePolygon(rear_wheel_x, rear_wheel_y, yaw, half_length, half_width, wheel_base, color):

            lf = half_length + wheel_base / 2
            lr = half_length - wheel_base / 2

            x1 = rear_wheel_x - lr * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = rear_wheel_y - lr * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = rear_wheel_x + lf * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = rear_wheel_y + lf * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = rear_wheel_x + lf * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = rear_wheel_y + lf * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = rear_wheel_x - lr * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = rear_wheel_y - lr * math.sin(yaw) + half_width * math.cos(yaw)
            polygon = patches.Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], closed=True, edgecolor=color, facecolor=(1, 1, 1, 0))
            return polygon

        fig = plt.gcf()
        ax = fig.gca()
        for x, y, yaw in zip(xs, ys, yaws):
            polygon = makePolygon(rear_wheel_x=x, rear_wheel_y=y, yaw=yaw, half_length=self.length_/2, half_width=self.width_/2, wheel_base=self.wheel_base_, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)
    
class CrabViz(Viz):

    def __init__(self, length, width, color='green') -> None:
        super().__init__()
        self.length_ = length
        self.width_ = width
        self.color_ = color

    def plotVehicle(self, xs: list[float], ys: list[float], yaws: list[float]):

        def makePolygon(center_x, center_y, yaw, half_length, half_width, color):

            x1 = center_x - half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y1 = center_y - half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x2 = center_x + half_length * math.cos(yaw) + half_width * math.sin(yaw)
            y2 = center_y + half_length * math.sin(yaw) - half_width * math.cos(yaw)
            x3 = center_x + half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y3 = center_y + half_length * math.sin(yaw) + half_width * math.cos(yaw)
            x4 = center_x - half_length * math.cos(yaw) - half_width * math.sin(yaw)
            y4 = center_y - half_length * math.sin(yaw) + half_width * math.cos(yaw)
            polygon = patches.Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], closed=True, edgecolor=color, facecolor=(1, 1, 1, 0))
            return polygon

        fig = plt.gcf()
        ax = fig.gca()
        init_yaw = yaws[0]
        for x, y, yaw in zip(xs, ys, yaws):
            polygon = makePolygon(center_x=x, center_y=y, yaw=init_yaw, half_length=self.length_/2, half_width=self.width_/2, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)