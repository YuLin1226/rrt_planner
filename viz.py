#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

class Viz:

    def __init__(self, fig) -> None:
        self.fig_ = fig

    def plotVehicle(self, xs:list[float], ys:list[float], yaws:list[float]):
        # this is a basic method.
        self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        line = ax.plot(xs, ys, 'k-')
        

        # lines = [vf_line, vr_line, theta_f_line, theta_r_line]
        # ax1.legend(lines, [line.get_label() for line in lines], loc='lower right', bbox_to_anchor=(0.98, 0.02))
        # # ax1.legend(lines, [line.get_label() for line in lines], loc='upper left', bbox_to_anchor=(0.02, 0.98))
        ax.legend()


    def setTitle(self, title='title'):
        self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        ax.set_title(title)

    def vizOn(self):
        self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        ax.set_xlabel("X(m)")
        ax.set_ylabel("Y(m)")

        # labels = ['Planned Path', 'Movement of Crab Mode', 'Movement of Tangential Mode', 'Movement of Car-like Robots']
        labels = ['Planned Path', 'Movement of Crab Mode', 'Movement of Tangential Mode', 'Movement of Differential Drive Mode']

        # Adding legend with custom labels and colors
        legend_labels = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#ADD8E6', markersize=10),
            # Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10)
        ]

        ax.legend(legend_labels, labels, loc='lower right')
        ax.grid(True)
        plt.show()

class CircleShapedViz(Viz):

    def __init__(self, fig, circle_radius, color='green') -> None:
        super().__init__(fig=fig)
        self.circle_radius_ = circle_radius
        self.color_ = color

    def plotVehicle(self, xs: list[float], ys: list[float], yaws: list[float]):
        # self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        for x, y in zip(xs, ys):
            circle = patches.Circle((x, y), self.circle_radius_, color=self.color_)
            ax.add_patch(circle)
        return super().plotVehicle(xs, ys, yaws)
    
class TangentialViz(Viz):

    def __init__(self, fig, length, width, color='blue') -> None:
        super().__init__(fig=fig)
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

        # self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        for x, y, yaw in zip(xs, ys, yaws):
            polygon = makePolygon(center_x=x, center_y=y, yaw=yaw, half_length=self.length_/2, half_width=self.width_/2, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)

class CarlikeViz(Viz):

    def __init__(self, fig, length, width, wheel_base, color='yellow') -> None:
        super().__init__(fig=fig)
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

        # self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        for x, y, yaw in zip(xs, ys, yaws):
            polygon = makePolygon(rear_wheel_x=x, rear_wheel_y=y, yaw=yaw, half_length=self.length_/2, half_width=self.width_/2, wheel_base=self.wheel_base_, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)
    
class CrabViz(Viz):

    def __init__(self, fig, length, width, color='green') -> None:
        super().__init__(fig=fig)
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

        # self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        init_yaw = 0#yaws[0]
        for x, y, yaw in zip(xs, ys, yaws):
            polygon = makePolygon(center_x=x, center_y=y, yaw=init_yaw, half_length=self.length_/2, half_width=self.width_/2, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)
    
class DiffViz(Viz):

    def __init__(self, fig, length, width, color='green') -> None:
        super().__init__(fig=fig)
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

        # self.fig_ = plt.gcf()
        ax = self.fig_.gca()
        for x, y, yaw in zip(xs, ys, yaws):
            yaw = yaw + math.pi/2
            polygon = makePolygon(center_x=x, center_y=y, yaw=yaw, half_length=self.length_/2, half_width=self.width_/2, color=self.color_)
            ax.add_patch(polygon)
        return super().plotVehicle(xs, ys, yaws)