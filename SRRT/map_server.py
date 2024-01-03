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
        resolution = 0.01, for example, represents 1 grid has 0.01m length.
        """
        map_image = cv2.imread(file_name)
        self.map_ = cv2.cvtColor(map_image, cv2.COLOR_RGB2GRAY)
        self.offset_ = offset
        self.res_ = resolution
    
    def transformPositionToMapGrid(self, x, y):
        x_grid = round((x - self.offset_[0]) / self.res_)
        y_grid = round((y - self.offset_[1]) / self.res_)
        return x_grid, y_grid
        
    def getMapGridValue(self, x_grid, y_grid):
        size_y, size_x = np.shape(self.map_)
        assert self.map_ is not None, "Error: Map has not been loaded."
        # We need to add "-1" behind cuz number starts from 0.
        assert x_grid >= 0 and x_grid <= size_x - 1, "Grid Out of Map Range: (%f ,%f ), But (%f ,%f )"%(size_x, size_y, x_grid, y_grid)
        assert y_grid >= 0 and y_grid <= size_y - 1, "Grid Out of Map Range: (%f ,%f ), But (%f ,%f )"%(size_x, size_y, x_grid, y_grid)
        # Cuz the map direction is:
        # x
        # |
        # |
        # |_ _ _ _ y
        # But the position direction is opposite, so map value shoule be [y_grid, x_grid]
        return self.map_[y_grid, x_grid]
    
    def checkCollision(self, x_grid, y_grid):
        """
        Return True represents a collided grid.
        """
        size_y, size_x = np.shape(self.map_)
        # We need to add "-1" behind cuz number starts from 0.
        if x_grid < 0 or x_grid > size_x - 1 or y_grid < 0 or y_grid > size_y - 1:
            return True
        val = self.getMapGridValue(x_grid, y_grid)
        return val == 0 or val == 128
        
    def extendMapWithInflationLayer(self, inflation_width=0.1):
    
        def findObstaclePositions(map_image):
            obstacle_positions = np.where(map_image == 0)
            return list(zip(obstacle_positions[1], obstacle_positions[0]))
        
        inflation_grid_width = int(inflation_width / self.res_)
        obstacle_positions = findObstaclePositions(self.map_)
        size_y, size_x = np.shape(self.map_)
        for pos in obstacle_positions:
            if pos[0] == 0 or pos[1] == 0 or pos[0] == size_x - 1 or pos[1] == size_y - 1:
                continue
            cv2.circle(self.map_, pos, inflation_grid_width, 128, thickness=cv2.FILLED)
        for pos in obstacle_positions:
            if pos[0] == 0 or pos[1] == 0 or pos[0] == size_x - 1 or pos[1] == size_y - 1:
                continue
            self.map_[pos[1], pos[0]] = 0