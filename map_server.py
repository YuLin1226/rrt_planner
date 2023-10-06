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
        x_grid = round((x - self.offset_[0]) / self.res_)
        y_grid = round((y - self.offset_[1]) / self.res_)
        return x_grid, y_grid
        
    def getMapGridValue(self, x_grid, y_grid):
        size_x, size_y = np.shape(self.map_)
        assert self.map_ is not None, "Error: Map has not been loaded."
        assert x_grid >= 0 and x_grid <= size_x, "Grid Out of Map Range: (%f ,%f ), But (%f ,%f )"%(size_x, size_y, x_grid, y_grid)
        assert y_grid >= 0 and y_grid <= size_y, "Grid Out of Map Range: (%f ,%f ), But (%f ,%f )"%(size_x, size_y, x_grid, y_grid)
        return self.map_[x_grid, y_grid]
    
    def checkCollision(self, x, y):
        """
        Return True represents a collided grid.
        """
        x_grid, y_grid = self.transformPositionToMapGrid(x, y)
        size_x, size_y = np.shape(self.map_)
        if x_grid < 0 or x_grid > size_x or y_grid < 0 or y_grid > size_y:
            return True
        val = self.getMapGridValue(x_grid, y_grid)
        return val == 0
        