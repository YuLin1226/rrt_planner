import csv

class Writer:
    def __init__(self) -> None:
        pass

    def saveTrajectoryAsCSV(self, trajectory):
        # 開啟輸出的 CSV 檔案
        with open('output.csv', 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['X', 'Y', 'YAW', 'VX', 'VY', 'W', 'FrontWheel_SteerAngle', 'FrontWheel_TravelSpeed', 'RearWheel_SteerAngle', 'RearWheel_TravelSpeed', 'TimeStamp', 'Motion_Mode'])

            for node in trajectory:
                writer.writerow([ 
                    node.x_, 
                    node.y_,
                    node.yaw_,
                    node.vx_, 
                    node.vy_,
                    node.w_,
                    node.front_wheel_.steer_angle_,
                    node.front_wheel_.travel_speed_,
                    node.rear_wheel_.steer_angle_,
                    node.rear_wheel_.travel_speed_,
                    node.time_stamp_,
                    node.motion_mode_
                    ])