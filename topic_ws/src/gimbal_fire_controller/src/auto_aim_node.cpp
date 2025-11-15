#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "geometry_msgs/msg/point32.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "cv_bridge/cv_bridge.h"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include "tasks/detector.hpp"
#include "tools/img_tools.hpp"
#include "fmt/core.h"
#include "kalman/kalman3d.hpp"
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <opencv2/core/eigen.hpp>

/* =====================  工具：NaN/Inf 检查  ===================== */
template<typename T>
inline bool is_finite(const T& x) { return std::isfinite(x); }

inline bool is_finite(const Eigen::Vector3d& v)
{
    return is_finite(v.x()) && is_finite(v.y()) && is_finite(v.z());
}

inline bool is_finite(const geometry_msgs::msg::Quaternion& q)
{
    return is_finite(q.x) && is_finite(q.y) &&
           is_finite(q.z) && is_finite(q.w);
}
/* =================================================================== */

/* ---------- 全局变量 ---------- */
static Kalman3D g_kf;

/* ---------- 相机→云台 旋转矩阵 ---------- */
static const cv::Mat R_gc = (cv::Mat_<double>(3,3) <<
     0, 0,  1,
     -1,  0, 0,
     0,  -1,  0);
static const cv::Mat R_cg = (cv::Mat_<double>(3,3) <<//将预测的云台系转换为相机系
     0, -1,  0,
     0,  0, -1,
     1,  0,  0);
static const cv::Mat camera_matrix =
    (cv::Mat_<double>(3, 3) << 
    579.01686854, 0, 360,
     0, 579.01686854, 270,
     0, 0, 1);

static const cv::Mat distort_coeffs =
    (cv::Mat_<double>(1, 5) << 0, 0, 0, 0, 0);

static const double LIGHTBAR_LENGTH = 0.055;
static const double ARMOR_WIDTH     = 0.135;

static const std::vector<cv::Point3f> object_points{
    {-ARMOR_WIDTH / 2.0f, -LIGHTBAR_LENGTH / 2.0f, 0.0f},
    { ARMOR_WIDTH / 2.0f, -LIGHTBAR_LENGTH / 2.0f, 0.0f},
    { ARMOR_WIDTH / 2.0f,  LIGHTBAR_LENGTH / 2.0f, 0.0f},
    {-ARMOR_WIDTH / 2.0f,  LIGHTBAR_LENGTH / 2.0f, 0.0f}};

static const std::vector<cv::Point3f> armor_center_in_object_frame = {{0.0f, 0.0f, 0.0f}};

/* ---------- 工具：坐标系转换 ---------- */
static Eigen::Vector3d transformPoint(const Eigen::Vector3d& p_in_gimbal,
                                      const geometry_msgs::msg::Transform& tf)
{
    tf2::Quaternion q(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w);
    tf2::Vector3 v(p_in_gimbal.x(), p_in_gimbal.y(), p_in_gimbal.z());
    tf2::Vector3 v_out = tf2::quatRotate(q, v);
    return Eigen::Vector3d(v_out.x(), v_out.y(), v_out.z());
}

/* =====================  ROS2 节点  ===================== */
class AutoAimNode : public rclcpp::Node
{
public:
    AutoAimNode() : Node("auto_aim_node")
    {
        image_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/image_raw", 10,
            [this](const sensor_msgs::msg::Image::SharedPtr msg)
            {
                cv_bridge::CvImagePtr cv_ptr;
                try {
                    cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
                } catch (const std::exception& e) {
                    RCLCPP_ERROR(get_logger(), "cv_bridge exception: %s", e.what());
                    return;
                }
                process(cv_ptr->image, msg->header.stamp); 
            });

        gimbal_pub_ = create_publisher<geometry_msgs::msg::Point32>("/cmd_gimbal", 10);
        pred_pub_   = create_publisher<geometry_msgs::msg::PointStamped>("/pred_point", 10);

        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    }

private:
    void process(cv::Mat img, const rclcpp::Time& image_stamp) 
    {
        auto armors = detector_.detect(img);
        if (armors.empty())
        { cv::imshow("ros2_sim", img); cv::waitKey(1); return; } 

        const auto& armor = armors.front();
        tools::draw_points(img, armor.points);

        /* -------- PnP：IPPE -------- */
        std::vector<cv::Point2f> img_points{
            armor.left.top, armor.right.top,
            armor.right.bottom, armor.left.bottom};
        cv::Mat rvec_cam, tvec_cam; 
        cv::solvePnP(object_points, img_points,
                     camera_matrix, distort_coeffs,
                     rvec_cam, tvec_cam, false, cv::SOLVEPNP_IPPE);

        /* -------- 绘制 PnP 中心 -------- */
        std::vector<cv::Point2f> tvec_2d; 
        cv::projectPoints(armor_center_in_object_frame, 
                          rvec_cam, tvec_cam, camera_matrix, distort_coeffs,
                          tvec_2d);
        if (!tvec_2d.empty()) 
        { 
            cv::circle(img, tvec_2d[0], 6, cv::Scalar(0, 255, 0), -1);   
            cv::putText(img, "ippe", tvec_2d[0] + cv::Point2f(5, -5),
                        cv::FONT_HERSHEY_PLAIN, 1.0, cv::Scalar(0, 255, 0), 2);
        }    

        cv::Mat tvec_gimbal_mat = R_gc * tvec_cam; 
        tools::draw_text(img, fmt::format("tvec.gimbal_link: x{: .2f} y{: .2f} z{: .2f}",
                                          tvec_gimbal_mat.at<double>(0),
                                          tvec_gimbal_mat.at<double>(1),
                                          tvec_gimbal_mat.at<double>(2)), 
                         cv::Point2f(10, 60), 0.9, cv::Scalar(0, 255, 255), 3);

        /* =====================  TF + 滤波  ===================== */
        try 
        {
            /* 1. odom ← gimbal_link */
            geometry_msgs::msg::TransformStamped tf_stamped =
                tf_buffer_->lookupTransform("odom", "gimbal_link",
                                            image_stamp, tf2::durationFromSec(0.05)); 
            if (!is_finite(tf_stamped.transform.rotation))
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                     "TF rotation invalid (NaN/Inf)");
                return;
            }

            /* 2. 云台系坐标 */
            Eigen::Vector3d z_gimbal(tvec_gimbal_mat.at<double>(0),
                                     tvec_gimbal_mat.at<double>(1),
                                     tvec_gimbal_mat.at<double>(2)); 
            if (!is_finite(z_gimbal))
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                     "tvec_gimbal contains NaN/Inf");
                return;
            }

            /* 3. 转到 odom */
            Eigen::Vector3d z_odom = transformPoint(z_gimbal, tf_stamped.transform);
            if (!is_finite(z_odom))
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                     "z_odom contains NaN/Inf");
                return;
            }

            tools::draw_text(img, fmt::format("tvec.z_odom: x{: .2f} y{: .2f} z{: .2f}",
                                          z_odom.x(),
                                          z_odom.y(),
                                          z_odom.z()), 
                         cv::Point2f(10, 30), 0.9, cv::Scalar(0, 255, 255), 3);

            /* 4. 卡尔曼 */
            g_kf.predict(); 
            g_kf.update(z_odom);
            double dist     = g_kf.getPos().norm(); 
            double fly_time = dist /50;
            Eigen::Vector3d fut_odom = g_kf.future_pos(fly_time);
            if (!is_finite(fut_odom))
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                     "future_pos contains NaN/Inf");
                return;
            }

            /* 5. 转回云台系 */
            geometry_msgs::msg::TransformStamped tf_inv =
                tf_buffer_->lookupTransform("gimbal_link", "odom", image_stamp); 
            if (!is_finite(tf_inv.transform.rotation))
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                     "TF inv rotation invalid (NaN/Inf)");
                return;
            }

            Eigen::Vector3d fut_gimbal = transformPoint(fut_odom, tf_inv.transform);
            if (!is_finite(fut_gimbal))
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                     "fut_gimbal contains NaN/Inf");
                return;
            }

            /* 6. 计算角度 */
            double yaw   = std::atan2(fut_odom.y(), fut_odom.x()); 
            double pitch = std::atan2(-fut_odom.z(),
                                      std::sqrt(fut_odom.x()*fut_odom.x() +
                                                fut_odom.z()*fut_odom.z())); 

            /* 7. 发布 */
            geometry_msgs::msg::Point32 cmd;
            cmd.x = static_cast<float>(pitch + 1.50 * M_PI / 180.0);//+ 5.0 * M_PI / 180.0
            cmd.y = static_cast<float>(yaw);
            cmd.z = (fut_gimbal.norm() < 10.0) ? 1.0f : 0.0f;
            gimbal_pub_->publish(cmd);

            /* 7. 云台系 → 相机系 */
            Eigen::Vector3d fut_cam;
            Eigen::Matrix3d R_cg_eigen;
            cv2eigen(R_cg, R_cg_eigen);          // 把 cv::Mat 转成 Eigen::Matrix3d
            fut_cam = R_cg_eigen * fut_gimbal;       
            
            /* 8. 可视化预测点 */
            std::vector<cv::Point3f> future_3d = {
                cv::Point3f(fut_cam.x(), fut_cam.y(), fut_cam.z())};
            std::vector<cv::Point2f> future_2d;
            cv::Mat rvec_zero = cv::Mat::zeros(3, 1, CV_64F);
            cv::Mat tvec_zero = cv::Mat::zeros(3, 1, CV_64F);
            cv::projectPoints(future_3d, rvec_zero, tvec_zero,
                              camera_matrix, distort_coeffs, future_2d);

            if (!future_2d.empty()) 
            {
                cv::circle(img, future_2d[0], 8, cv::Scalar(0, 0, 255), -1);
                cv::putText(img, "predict", future_2d[0] + cv::Point2f(5, -5),
                            cv::FONT_HERSHEY_PLAIN, 1.2,
                            cv::Scalar(0, 0, 255), 2);
            }
        } 
        catch (const tf2::TransformException& ex) 
        {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                                 "TF2 exception: %s", ex.what());
        }

        cv::imshow("ros2_sim", img);
        if (cv::waitKey(1) == 'q') cv::destroyAllWindows();
    }

    /* ---------- 成员 ---------- */
    auto_aim::Detector detector_;
    rclcpp::Publisher<geometry_msgs::msg::Point32>::SharedPtr gimbal_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr pred_pub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
};

/* =====================  main  ===================== */
int main(int argc, char* argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<AutoAimNode>());
    rclcpp::shutdown();
    return 0;
}