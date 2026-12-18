#pragma once

#include <atomic>
#include <mutex>
#include <vector>
#include <cstddef>
#include <Eigen/Dense>
#include <Eigen/Geometry>

enum class InterpolationSpace {
    JOINT,
    CARTESIAN
};

enum class ProfileType {
    LINEAR,
    TRAPEZOIDAL,
    MINJERK
};

struct InterpolatorConfig {
    int    control_freq;
    int    comm_freq;
    int    n_dof;
    double max_linear_vel;
    double max_angular_vel;

    // rad/s per joint; empty or wrong size falls back to max_angular_vel.
    std::vector<double> max_joint_vel;

    double joint_vel_margin = 0.85;
};

// Joint/Cartesian trajectory interpolation.
class MotionGenerator {
public:
    explicit MotionGenerator(const InterpolatorConfig& config);

    void planJoint(const Eigen::VectorXd& q_start, const Eigen::VectorXd& q_end,
                   ProfileType profile = ProfileType::TRAPEZOIDAL);

    void planCartesian(const Eigen::Isometry3d& T_start, const Eigen::Isometry3d& T_end,
                       ProfileType profile = ProfileType::TRAPEZOIDAL);

    Eigen::VectorXd   getCurrentJoint()     const;
    Eigen::Isometry3d getCurrentCartesian() const;
    // Base-frame twist of the last stepped segment, zero when the plan is done.
    Eigen::Matrix<double, 6, 1> getCurrentCartesianVelocity() const;

    // Measured command interval, used to size the plan length.
    void setCommandInterval(double dt_s);

    bool step();
    bool isDone() const;
    // After a joint plan the Cartesian buffer is stale.
    bool isCartesianSpace() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return space_ == InterpolationSpace::CARTESIAN && !cartesian_waypoints_.empty();
    }
    void reset();

private:
    int    computeJointSteps    (const Eigen::VectorXd& q_start, const Eigen::VectorXd& q_end,
                                 ProfileType profile)                                             const;
    // Peak ds/dt of a unit-duration profile.
    static double profilePeakRate(ProfileType profile);
    int    computeCartesianSteps(const Eigen::Isometry3d& T_start, const Eigen::Isometry3d& T_end)  const;
    double applyProfile         (double t, ProfileType profile) const;
    double trapezoidalProfile   (double t) const;
    double linearProfile        (double t) const;
    double minJerkProfile       (double t) const;


private:
    InterpolatorConfig config_;
    std::atomic<int>   min_steps_;
    double             cmd_interval_s_ = 0.0;
    InterpolationSpace space_;
    mutable std::mutex mtx_;

    std::vector<Eigen::VectorXd>   joint_waypoints_;
    int                            joint_idx_ = 0;

    std::vector<Eigen::Isometry3d> cartesian_waypoints_;
    int                            cartesian_idx_ = 0;
    Eigen::Matrix<double, 6, 1>    cartesian_vel_ = Eigen::Matrix<double, 6, 1>::Zero();
};
