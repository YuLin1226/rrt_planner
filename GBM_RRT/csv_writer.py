import csv

class Writer:
    @staticmethod
    def saveTrajectoryAsCSV(trajectory, file_name:str):
        # 開啟輸出的 CSV 檔案
        with open(file_name, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                ['X', 'Y', 'YAW', 'TimeStamp', 'Motion_Mode', 'Parent_Idx',
                 'FW_speed_poly_1_a', 'FW_speed_poly_1_b', 'FW_speed_poly_1_c',
                 'FW_speed_poly_2_a', 'FW_speed_poly_2_b', 'FW_speed_poly_2_c',
                 'FW_steer_poly_1_a', 'FW_steer_poly_1_b', 'FW_steer_poly_1_c',
                 'FW_steer_poly_2_a', 'FW_steer_poly_2_b', 'FW_steer_poly_2_c',
                 'RW_speed_poly_1_a', 'RW_speed_poly_1_b', 'RW_speed_poly_1_c',
                 'RW_speed_poly_2_a', 'RW_speed_poly_2_b', 'RW_speed_poly_2_c',
                 'RW_steer_poly_1_a', 'RW_steer_poly_1_b', 'RW_steer_poly_1_c',
                 'RW_steer_poly_2_a', 'RW_steer_poly_2_b', 'RW_steer_poly_2_c'])

            for node in trajectory:
                if node.parent_idx_ is None:
                    parent_idx = -1
                else:
                    parent_idx = node.parent_idx_
                writer.writerow([ 
                    node.x_, 
                    node.y_,
                    node.yaw_,
                    node.time_stamp_,
                    node.motion_mode_,
                    parent_idx,
                    node.front_wheel_.travel_polynomials_[0].a_,
                    node.front_wheel_.travel_polynomials_[0].b_,
                    node.front_wheel_.travel_polynomials_[0].c_,
                    node.front_wheel_.travel_polynomials_[1].a_,
                    node.front_wheel_.travel_polynomials_[1].b_,
                    node.front_wheel_.travel_polynomials_[1].c_,
                    node.front_wheel_.steer_polynomials_[0].a_,
                    node.front_wheel_.steer_polynomials_[0].b_,
                    node.front_wheel_.steer_polynomials_[0].c_,
                    node.front_wheel_.steer_polynomials_[1].a_,
                    node.front_wheel_.steer_polynomials_[1].b_,
                    node.front_wheel_.steer_polynomials_[1].c_,
                    node.rear_wheel_.travel_polynomials_[0].a_,
                    node.rear_wheel_.travel_polynomials_[0].b_,
                    node.rear_wheel_.travel_polynomials_[0].c_,
                    node.rear_wheel_.travel_polynomials_[1].a_,
                    node.rear_wheel_.travel_polynomials_[1].b_,
                    node.rear_wheel_.travel_polynomials_[1].c_,
                    node.rear_wheel_.steer_polynomials_[0].a_,
                    node.rear_wheel_.steer_polynomials_[0].b_,
                    node.rear_wheel_.steer_polynomials_[0].c_,
                    node.rear_wheel_.steer_polynomials_[1].a_,
                    node.rear_wheel_.steer_polynomials_[1].b_,
                    node.rear_wheel_.steer_polynomials_[1].c_
                    ])