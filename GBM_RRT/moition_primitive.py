#!/usr/bin/python3
# -*- coding: UTF-8 -*-
from __future__ import annotations
import random
import math
import numpy as np
from bresenham import bresenham
from pathlib import Path

from general_bicycle_model import GeneralizedBicycleModelNode, wheelInfo
from generate_random_polynomial import Polynomial, PolynomialMethods
from viz import Visualization

BASE = Path(__file__).resolve().parents[0]

class RRT:

    def __init__(self) -> None:
        
        self.to_check_collision_ = False
        self.map_server_ = None
        self.viz_ = None

        self.nodes_ = list()
        self.start_node_ = None
        self.goal_node_ = None

        # Sample Parameters
        self.sample_range_x_ = [0, 15]
        self.sample_range_y_ = [0, 8]
        self.prob_to_select_goal_as_sample_ = 50

        self.wheel_base_ = 1
        self.tolerance_ = 1
        self.goal_reached_ = False
        self.iteration_nums_ = 5000
        self.travel_speed_num_candidate_ = 5
        self.steer_angle_num_candidate_ = 10
        self.front_travel_speed_num_candidate_ = 5
        self.rear_travel_speed_num_candidate_ = 5

        self.dist_weight_ = 1
        self.angle_weight_ = 0
        self.select_length_for_nearest_indices_ = 3

        self.wheel_max_travel_speed_ = 0.3
        self.wheel_min_travel_speed_ = 0.0
        self.wheel_max_travel_speed_inc_rate_ = 0.075
        self.wheel_min_travel_speed_inc_rate_ = -0.075
        self.wheel_max_steer_angel_ = np.deg2rad(90)
        self.wheel_min_steer_angel_ = np.deg2rad(-90)
        self.wheel_max_steer_angel_inc_rate_ = np.deg2rad(2.5)
        self.wheel_min_steer_angel_inc_rate_ = np.deg2rad(-2.5)
        self.wheel_max_steer_angel_for_ackermann_ = np.deg2rad(75)
        self.wheel_min_steer_angel_for_ackermann_ = np.deg2rad(-75)
        self.T_ = 5


    def makeMotionPrimitive(self, init_node: GeneralizedBicycleModelNode, motion_mode:str):

        self.nodes_.append(init_node)
        start_node_idx = 0

        if motion_mode == 'crab':
            can_switch_to_ackermann, crab_to_ackermann_candidates = self.makeSwitchNodeFromCrabToAckermann(last_node_idx=start_node_idx)
            can_switch_to_differential, crab_to_differential_candidates = self.makeSwitchNodeFromCrabToDifferential(last_node_idx=start_node_idx)
            candidates = self.makeCrabNodeCandidates(last_node_idx=start_node_idx)
            # if can_switch_to_ackermann:
            #     candidates = candidates + crab_to_ackermann_candidates
            # if can_switch_to_differential:
            #     candidates = candidates + crab_to_differential_candidates
            

        if motion_mode == 'differential':
            can_switch_to_crab, differential_to_crab_node = self.makeSwitchNodeFromDifferentialToCrab(last_node_idx=start_node_idx)
            candidates = self.makeDifferentialNodeCandidates(last_node_idx=start_node_idx)
            # if can_switch_to_crab:
            #     candidates.append(differential_to_crab_node)
            

        if motion_mode == 'ackermann':
            can_switch_to_crab, ackermann_to_crab_candidates = self.makeSwitchNodeFromAckermannToCrab(last_node_idx=start_node_idx)
            candidates = self.makeAckermannSteeringNodeCandidates(last_node_idx=start_node_idx)
            # if can_switch_to_crab:
            #     candidates = candidates + ackermann_to_crab_candidates

        for candidate in candidates:
            self.nodes_.append(candidate)

        return self.nodes_

    def makeCrabNodeCandidates(self, last_node_idx) -> list[GeneralizedBicycleModelNode]:

        last_node = self.nodes_[last_node_idx]
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_travel = False
        negative_equivalence_for_steer = False
        # Check crab condition: vf=vr, sf=sr (as well as dv, ds)
        v_check, vf, vr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert v_check, "Crab - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert dv_check, "Crab - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert s_check, "Crab - steer error: %f != %f"%(sf, sr)
        ds_check, dsf, dsr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert ds_check, "Crab - steer derivative error: %f != %f"%(dsf, dsr)


        travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.travel_speed_num_candidate_
        )

        steer_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_,
            f_min=self.wheel_min_steer_angel_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_,
            num_candidate=self.steer_angle_num_candidate_
        )

        crab_node_candidates = []
        for travel_polynomials in travel_polynomials_candidates:
            for steer_polynomials in steer_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                
                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
            
                crab_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="crab", parent_idx=last_node_idx)
                
                crab_node_candidates.append(crab_node)
        
        return crab_node_candidates
    
    def makeDifferentialNodeCandidates(self, last_node_idx) -> list[GeneralizedBicycleModelNode]:
        
        def makeInitNode(init_node:GeneralizedBicycleModelNode):
            travel_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, 0)]
            steer_polynomials = [Polynomial(0, 0, 0), Polynomial(0, 0, np.deg2rad(90))]
            front_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            rear_wheel_info = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
            return GeneralizedBicycleModelNode(
                front_wheel=front_wheel_info, rear_wheel=rear_wheel_info, time_stamp=init_node.time_stamp_,
                x=init_node.x_, y=init_node.y_, yaw=init_node.yaw_, motion_mode="None", parent_idx=None)

        def generateDifferentialSteerPolynomial(poly:Polynomial, half_T):
            cn = PolynomialMethods.computeCn(poly.a_, poly.b_, poly.c_, half_T)
            bn = PolynomialMethods.computeBn(poly.a_, poly.b_, half_T)
            an = 0
            return Polynomial(an, bn, cn)

        last_node = self.nodes_[last_node_idx]
        # We need this, 
        # cuz the init wheel_infos of start_node & goal_node are not suitable for differential mode.
        if last_node_idx == 0:
            last_node = makeInitNode(last_node)
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_steer = False
        # check diff condition (sf = sr = 90 deg, dsf = dsr = 0)
        s_check, s, _ = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        s_check, s, _ = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert s_check, "Differential - steer error: %f != %f"%(s, self.wheel_max_steer_angel_)
        ds_check, ds, _ = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.rear_wheel_.steer_polynomials_[-1], Polynomial(0, 0, self.wheel_max_steer_angel_), check_time, negative_equivalence_for_steer)
        assert ds_check, "Differential - steer derivative error: %f != %f"%(ds, 0)
        
        # make wheel polynomials
        front_travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.front_travel_speed_num_candidate_
        )
        rear_travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.rear_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.rear_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.rear_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.rear_travel_speed_num_candidate_
        )

        differential_steer_polynomial = generateDifferentialSteerPolynomial(last_node.front_wheel_.steer_polynomials_[-1], self.T_ / 2)
        differential_steer_polynomials = [differential_steer_polynomial, differential_steer_polynomial]

        differential_node_candidates = []
        for front_travel_polynomials in front_travel_polynomials_candidates:
            for rear_travel_polynomials in rear_travel_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
            
                differential_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="differential", parent_idx=last_node_idx)
                
                differential_node_candidates.append(differential_node)
        return differential_node_candidates

    def makeAckermannSteeringNodeCandidates(self, last_node_idx) -> list[GeneralizedBicycleModelNode]:
        
        last_node = self.nodes_[last_node_idx]
        # We have to input T/2 as specified time to get the init value of the polynomials.
        check_time = self.T_ / 2
        # negative equivalence
        negative_equivalence_for_travel = False
        negative_equivalence_for_steer = True
        # Check ackermann condition: vf=vr, sf=-sr (as well as dv, ds)
        v_check, vf, vr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert v_check, "Ackermann - travel speed error: %f != %f"%(vf, vr)
        dv_check, dvf, dvr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.travel_polynomials_[-1], last_node.rear_wheel_.travel_polynomials_[-1], check_time, negative_equivalence_for_travel)
        assert dv_check, "Ackermann - travel speed derivative error: %f != %f"%(dvf, dvr)
        s_check, sf, sr = PolynomialMethods.checkTwoPolynomialsValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert s_check, "Ackermann - steer error: %f != %f"%(sf, -sr)
        ds_check, dsf, dsr = PolynomialMethods.checkTwoPolynomialsDerivativeValueEquivalenceAtTime(last_node.front_wheel_.steer_polynomials_[-1], last_node.rear_wheel_.steer_polynomials_[-1], check_time, negative_equivalence_for_steer)
        assert ds_check, "Ackermann - steer derivative error: %f != %f"%(dsf, -dsr)

        # make wheel polynomials
        
        travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
            b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
            c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
            f_max=self.wheel_max_travel_speed_,
            f_min=self.wheel_min_travel_speed_,
            df_max=self.wheel_max_travel_speed_inc_rate_,
            df_min=self.wheel_min_travel_speed_inc_rate_,
            T=self.T_,
            num_candidate=self.travel_speed_num_candidate_
        )
        steer_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
            a0=last_node.front_wheel_.steer_polynomials_[-1].a_,
            b0=last_node.front_wheel_.steer_polynomials_[-1].b_,
            c0=last_node.front_wheel_.steer_polynomials_[-1].c_,
            f_max=self.wheel_max_steer_angel_for_ackermann_,
            f_min=self.wheel_min_steer_angel_for_ackermann_,
            df_max=self.wheel_max_steer_angel_inc_rate_,
            df_min=self.wheel_min_steer_angel_inc_rate_,
            T=self.T_,
            num_candidate=self.steer_angle_num_candidate_
        )

        ackermann_node_candidates = []
        for travel_polynomials in travel_polynomials_candidates:
            for steer_polynomials in steer_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                negative_steer_polynomials = PolynomialMethods.negativePolynomials(steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=negative_steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
                
                ackermann_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="ackermann", parent_idx=last_node_idx)
                
                ackermann_node_candidates.append(ackermann_node)
        
        return ackermann_node_candidates
    
    def makeSwitchNodeFromCrabToAckermann(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]

        # check if possible to switch to ackermann: Whether can "steer_f" and "steer_r" be 0 within a period T.
        target_steer = np.deg2rad(0)
        is_switch_to_ackermann_successful = PolynomialMethods.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=target_steer, 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_ackermann_successful:
            steer_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_steer, 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            
            travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_,
                num_candidate=self.travel_speed_num_candidate_
            )

            switch_candidates = []
            for travel_polynomials in travel_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                negative_steer_polynomials = PolynomialMethods.negativePolynomials(steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=negative_steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)
                
                new_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="crab/ackermann", parent_idx=last_node_idx)
                
                switch_candidates.append(new_node)
            
            return is_switch_to_ackermann_successful, switch_candidates
        
        return False, last_node
    
    def makeSwitchNodeFromCrabToDifferential(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]

        # check if possible to switch to diff: whether can "steer_f" and "steer_r" be pi/2 within a period T.
        target_steer = np.deg2rad(90)
        is_switch_to_differential_successful = PolynomialMethods.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=target_steer, 
            f_max=self.wheel_max_steer_angel_, 
            f_min=self.wheel_min_steer_angel_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_differential_successful:
            steer_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_steer, 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_,
                num_candidate=self.travel_speed_num_candidate_
            )
            switch_candidates = []
            for travel_polynomials in travel_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)

                new_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="crab/differential", parent_idx=last_node_idx)
        
                switch_candidates.append(new_node)

            return is_switch_to_differential_successful, switch_candidates
        
        return False, last_node
    
    def makeSwitchNodeFromAckermannToCrab(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        steer_poly_2 = last_node.front_wheel_.steer_polynomials_[-1]
        # check if possible to switch to crab: whether can "steer_f" and "steer_r" be 0 within a period T.
        target_steer = np.deg2rad(0)
        is_switch_to_crab_successful = PolynomialMethods.canConvergeToValue(
            polynomial=steer_poly_2, 
            value=target_steer, 
            f_max=self.wheel_max_steer_angel_for_ackermann_, 
            f_min=self.wheel_min_steer_angel_for_ackermann_, 
            df_max=self.wheel_max_steer_angel_inc_rate_, 
            df_min=self.wheel_min_steer_angel_inc_rate_, 
            T=self.T_)
        if is_switch_to_crab_successful:
            steer_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_steer, 
                last_an=steer_poly_2.a_, 
                last_bn=steer_poly_2.b_, 
                last_cn=steer_poly_2.c_, 
                T=self.T_)
            
            travel_polynomials_candidates = PolynomialMethods.makePolynomialCandidates(
                a0=last_node.front_wheel_.travel_polynomials_[-1].a_,
                b0=last_node.front_wheel_.travel_polynomials_[-1].b_,
                c0=last_node.front_wheel_.travel_polynomials_[-1].c_,
                f_max=self.wheel_max_travel_speed_,
                f_min=self.wheel_min_travel_speed_,
                df_max=self.wheel_max_travel_speed_inc_rate_,
                df_min=self.wheel_min_travel_speed_inc_rate_,
                T=self.T_,
                num_candidate=self.travel_speed_num_candidate_
            )
            switch_candidates = []
            for travel_polynomials in travel_polynomials_candidates:
                front_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=steer_polynomials)
                negative_steer_polynomials = PolynomialMethods.negativePolynomials(steer_polynomials)
                rear_wheel = wheelInfo(travel_polynomials=travel_polynomials, steer_polynomials=negative_steer_polynomials)

                x, y, yaw = self.computeNextNodePose(
                    last_x=last_node.x_, 
                    last_y=last_node.y_, 
                    last_yaw=last_node.yaw_, 
                    front_wheel=front_wheel, 
                    rear_wheel=rear_wheel, 
                    T=self.T_)

                new_node = GeneralizedBicycleModelNode(
                    front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                    x=x, y=y, yaw=yaw, motion_mode="ackermann/crab", parent_idx=last_node_idx)
    
                switch_candidates.append(new_node)

            return is_switch_to_crab_successful, switch_candidates

        return False, last_node

    def makeSwitchNodeFromDifferentialToCrab(self, last_node_idx):
        
        last_node = self.nodes_[last_node_idx]
        # the name "_2" represents the latter poly in wheel_info.
        front_travel_poly_2 = last_node.front_wheel_.travel_polynomials_[-1]
        rear_travel_poly_2 = last_node.rear_wheel_.travel_polynomials_[-1]
        # check if possible to switch to crab: whether can "vf" and "vr" be (vf + vr) / 2 within a period T.
        vf = PolynomialMethods.computeValueAtSpecifiedTime(front_travel_poly_2, self.T_/2)    
        vr = PolynomialMethods.computeValueAtSpecifiedTime(rear_travel_poly_2, self.T_/2)    
        target_v = (vf + vr) / 2

        flag_1 = PolynomialMethods.canConvergeToValue(
            polynomial=front_travel_poly_2, 
            value=target_v, 
            f_max=self.wheel_max_travel_speed_, 
            f_min=self.wheel_min_travel_speed_, 
            df_max=self.wheel_max_travel_speed_inc_rate_, 
            df_min=self.wheel_min_travel_speed_inc_rate_, 
            T=self.T_)
        flag_2 = PolynomialMethods.canConvergeToValue(
            polynomial=front_travel_poly_2, 
            value=target_v, 
            f_max=self.wheel_max_travel_speed_, 
            f_min=self.wheel_min_travel_speed_, 
            df_max=self.wheel_max_travel_speed_inc_rate_, 
            df_min=self.wheel_min_travel_speed_inc_rate_, 
            T=self.T_)
        is_switch_to_crab_successful = flag_1 & flag_2
        if is_switch_to_crab_successful:
            new_front_travel_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_v, 
                last_an=front_travel_poly_2.a_, 
                last_bn=front_travel_poly_2.b_, 
                last_cn=front_travel_poly_2.c_, 
                T=self.T_)
            new_rear_travel_polynomials = PolynomialMethods.makePolynomialConvergeToValue(
                value=target_v, 
                last_an=rear_travel_poly_2.a_, 
                last_bn=rear_travel_poly_2.b_, 
                last_cn=rear_travel_poly_2.c_, 
                T=self.T_)
            differential_steer_polynomials = [Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_), Polynomial(0, 0, last_node.front_wheel_.steer_polynomials_[-1].c_)]
            front_wheel = wheelInfo(travel_polynomials=new_front_travel_polynomials, steer_polynomials=differential_steer_polynomials)
            rear_wheel = wheelInfo(travel_polynomials=new_rear_travel_polynomials, steer_polynomials=differential_steer_polynomials)
            # get next_node's pose
            x, y, yaw = self.computeNextNodePose(
                last_x=last_node.x_, 
                last_y=last_node.y_, 
                last_yaw=last_node.yaw_, 
                front_wheel=front_wheel, 
                rear_wheel=rear_wheel, 
                T=self.T_)
            # make new_node
            new_node = GeneralizedBicycleModelNode(
                front_wheel=front_wheel, rear_wheel=rear_wheel, time_stamp=last_node.time_stamp_ + self.T_,
                x=x, y=y, yaw=yaw, motion_mode="differential/crab", parent_idx=last_node_idx)

            return is_switch_to_crab_successful, new_node

        return False, last_node

    def computeNextNodePose(self, last_x:float, last_y:float, last_yaw:float, front_wheel:wheelInfo, rear_wheel:wheelInfo, T:float, num_interval=100):
        # Should we change this method to static one?
        "A node has 2 polynomial sets."
        x, y, yaw = last_x, last_y, last_yaw
        half_T = T / 2
        ts = np.linspace(0, half_T, num_interval) 
        dt = np.average(np.diff(ts))
        for i in range(2):
            for t in ts:
                front_wheel_travel_poly = front_wheel.travel_polynomials_[i]
                front_wheel_steer_poly = front_wheel.steer_polynomials_[i]
                rear_wheel_travel_poly = rear_wheel.travel_polynomials_[i]
                rear_wheel_steer_poly = rear_wheel.steer_polynomials_[i]
                front_speed = front_wheel_travel_poly.a_ * t**2 + front_wheel_travel_poly.b_ * t + front_wheel_travel_poly.c_
                front_steer = front_wheel_steer_poly.a_ * t**2 + front_wheel_steer_poly.b_ * t + front_wheel_steer_poly.c_
                rear_speed = rear_wheel_travel_poly.a_ * t**2 + rear_wheel_travel_poly.b_ * t + rear_wheel_travel_poly.c_
                rear_steer = rear_wheel_steer_poly.a_ * t**2 + rear_wheel_steer_poly.b_ * t + rear_wheel_steer_poly.c_
                vx = 0.5 * (front_speed * math.cos(front_steer) + rear_speed*math.cos(rear_steer))
                vy = 0.5 * (front_speed * math.sin(front_steer) + rear_speed*math.sin(rear_steer))
                w = (front_speed * math.sin(front_steer) - rear_speed*math.sin(rear_steer)) / self.wheel_base_
                x = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
                y = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
                yaw = yaw + w * dt
        return x, y, yaw
    
    
# -----------------------------Functions-----------------------------

def makeStartNode(x=0, y=0, yaw=0) -> GeneralizedBicycleModelNode:
    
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

def main1():

    def motionPrimitive_Differential():
        p = RRT()
        viz = Visualization()

        T = 20
        wheel_base = 0.8

        p.T_ = T
        viz.T_ = T
        p.wheel_base_ = wheel_base
        viz.wheel_base_ = wheel_base

        p.front_travel_speed_num_candidate_ = 5
        p.rear_travel_speed_num_candidate_ = 1
        start_node = makeStartNode()
        n1 = p.makeMotionPrimitive(init_node=start_node, motion_mode='differential')
        p.front_travel_speed_num_candidate_ = 1
        p.rear_travel_speed_num_candidate_ = 5
        start_node = makeStartNode()
        n2 = p.makeMotionPrimitive(init_node=start_node, motion_mode='differential')
        nodes = n1 + n2
        viz.plotPath(nodes)
        viz.plotVehicle(node_lists=nodes, length=1, width=0.6)
        # viz.plotSteerPolynomial(node=nodes[3])
        # viz.plotSpeedPolynomial(node=nodes[3])
        viz.vizOn(title="Differential Drive Motions")

    def motionPrimitive_Crab():

        p = RRT()
        viz = Visualization()

        T = 20
        wheel_base = 0.8

        p.T_ = T
        viz.T_ = T
        p.wheel_base_ = wheel_base
        viz.wheel_base_ = wheel_base
        
        p.travel_speed_num_candidate_ = 1
        p.steer_angle_num_candidate_ = 11

        start_node = makeStartNode()
        nodes = p.makeMotionPrimitive(init_node=start_node, motion_mode='crab')
    
        viz.plotPath(nodes)
        viz.plotVehicle(node_lists=nodes, length=1, width=0.6)
        # viz.plotSteerPolynomial(node=nodes[3])
        # viz.plotSpeedPolynomial(node=nodes[3])
        viz.vizOn(title="Crab Motions")

    def motionPrimitive_Tangential():

        p = RRT()
        viz = Visualization()

        T = 20
        wheel_base = 0.8

        p.T_ = T
        viz.T_ = T
        p.wheel_base_ = wheel_base
        viz.wheel_base_ = wheel_base
        
        p.travel_speed_num_candidate_ = 1
        p.steer_angle_num_candidate_ = 11

        start_node = makeStartNode()
        nodes = p.makeMotionPrimitive(init_node=start_node, motion_mode='ackermann')
    
        viz.plotPath(nodes)
        viz.plotVehicle(node_lists=nodes, length=1, width=0.6)
        # viz.plotSteerPolynomial(node=nodes[3])
        # viz.plotSpeedPolynomial(node=nodes[3])
        viz.vizOn(title="Tangentail Motions")

    motionPrimitive_Differential()
    motionPrimitive_Crab()
    motionPrimitive_Tangential()

if __name__ == '__main__' :

    main1()   
