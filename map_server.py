import cv2
import numpy as np

class MapServer:
    def __init__(self) -> None:
        self.map_ = None
        self.res_ = None
        self.offset_ = None

    def loadMapImage(self, file_name:str, offset, resolution):
        """
        offset = [x0, y0]
        resolution = 0.01, for example.
        """
        map_image = cv2.imread(file_name)
        self.map_ = cv2.cvtColor(map_image, cv2.COLOR_RGB2GRAY)
        self.offset_ = offset
        self.res_ = resolution
        self.x_boundary_ = [0, np.shape(self.map_)[0] * self.res_]
        self.y_boundary_ = [0, np.shape(self.map_)[1] * self.res_]
    
    def transformPositionToMapGrid(self, x, y):
        assert x > self.x_boundary_[0] and x < self.x_boundary_[1], "Position Out of Map Range: (%f ,%f )"%(x, y)
        assert y > self.y_boundary_[0] and y < self.y_boundary_[1], "Position Out of Map Range: (%f ,%f )"%(x, y)
        x_grid = round((x - self.offset_[0]) / self.res_)
        y_grid = round((y - self.offset_[1]) / self.res_)
        return x_grid, y_grid
        
    def getMapGridValue(self, x_grid, y_grid):
        assert self.map_ is not None, "Error: Map has not been loaded."
        return self.map_[x_grid, y_grid]
    
    def checkCollision(self, x, y):
        """
        Return True represents a collided grid.
        """
        x_grid, y_grid = self.transformPositionToMapGrid(x, y)
        val = self.getMapGridValue(x_grid, y_grid)
        return val == 0
        