#pragma once
#include <Eigen/Dense>

class Kalman3D {
public:
    explicit Kalman3D(double dt = 0.003333);
    Eigen::Vector3d predict();              // 预测并返回先验位置
    void update(const Eigen::Vector3d& z);  // 用新测量值修正
    Eigen::Vector3d future_pos(double t) const; // 预测 t 秒后位置
    Eigen::Vector3d getPos() const { return x_.head<3>(); }
private:
    double dt_;
    static constexpr int NX = 9;           // 状态维度
    static constexpr int NZ = 3;           // 观测维度
    Eigen::Matrix<double, NX, 1> x_;
    Eigen::Matrix<double, NX, NX> P_, F_, Q_;
    Eigen::Matrix<double, NZ, NX> H_;
    Eigen::Matrix<double, NZ, NZ> R_;
};