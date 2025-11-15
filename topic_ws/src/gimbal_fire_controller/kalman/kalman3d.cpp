#include "kalman3d.hpp"

Kalman3D::Kalman3D(double dt) : dt_(dt) {
    x_.setZero();
    P_.setIdentity();
    P_ *= 1.0;

    /* 匀加速模型 F */
    F_.setIdentity();
    F_.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
    F_.block<3, 3>(0, 6) = 0.5 * dt * dt * Eigen::Matrix3d::Identity();
    F_.block<3, 3>(3, 6) = dt * Eigen::Matrix3d::Identity();

    /* 观测矩阵 H */
    H_.setZero();
    H_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();

    /* 过程噪声 Q – DWNA 模型 */
    double q = 1.0;  // 加速度噪声谱密度
    Q_.setZero();
    Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    Q_.block<3, 3>(0, 0) = (dt_ * dt_ * dt_ * dt_ / 4.0) * I3;
    Q_.block<3, 3>(0, 3) = (dt_ * dt_ * dt_ / 2.0) * I3;
    Q_.block<3, 3>(0, 6) = (dt_ * dt_ / 2.0) * I3;
    Q_.block<3, 3>(3, 0) = (dt_ * dt_ * dt_ / 2.0) * I3;
    Q_.block<3, 3>(3, 3) = (dt_ * dt_) * I3;
    Q_.block<3, 3>(3, 6) = dt_ * I3;
    Q_.block<3, 3>(6, 0) = (dt_ * dt_ / 2.0) * I3;
    Q_.block<3, 3>(6, 3) = dt_ * I3;
    Q_.block<3, 3>(6, 6) = I3;
    Q_ *= q;

    /* 观测噪声 R */
    R_ = Eigen::Matrix3d::Identity() * 0.00001;
}

Eigen::Vector3d Kalman3D::predict() {
    x_ = F_ * x_;
    P_ = F_ * P_ * F_.transpose() + Q_;
    return x_.head<3>();
}

void Kalman3D::update(const Eigen::Vector3d& z) {
    Eigen::Vector3d y      = z - H_ * x_;
    Eigen::Matrix3d S      = H_ * P_ * H_.transpose() + R_;
    Eigen::Matrix<double, NX, NZ> K = P_ * H_.transpose() * S.inverse();
    x_ += K * y;
    P_ = (Eigen::Matrix<double, NX, NX>::Identity() - K * H_) * P_;
}

Eigen::Vector3d Kalman3D::future_pos(double t) const {
    return x_.head<3>() + t * x_.segment<3>(3) + 0.5 * t * t * x_.tail<3>();
}