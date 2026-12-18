#include "MotionGenerator.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <array>

MotionGenerator::MotionGenerator(const InterpolatorConfig& config)
    : config_(config)
    // floor of 1, otherwise an empty plan returns Identity as target
    , min_steps_(std::max(1, config.control_freq / config.comm_freq))
    , space_(InterpolationSpace::JOINT)
    , joint_idx_(0)
    , cartesian_idx_(0)
{}

void MotionGenerator::setCommandInterval(double dt_s) {
    if (!(dt_s > 0.0)) return;

    constexpr double kEma    = 0.2;
    constexpr double kShrink = 0.9;
    constexpr int    kMax    = 100;

    cmd_interval_s_ = (cmd_interval_s_ <= 0.0) ? dt_s
                                               : (1.0 - kEma) * cmd_interval_s_ + kEma * dt_s;

    // biased short: a plan longer than the command interval never reaches the target
    const int steps = static_cast<int>(std::lround(kShrink * cmd_interval_s_ * config_.control_freq));
    min_steps_.store(std::clamp(steps, 1, kMax), std::memory_order_relaxed);
}

double MotionGenerator::profilePeakRate(ProfileType profile) {
    switch (profile) {
        case ProfileType::MINJERK:     return 1.875;          // max of 30t^2(1-t)^2
        case ProfileType::TRAPEZOIDAL: return 1.0 / (1.0 - 0.2);  // must match ramp_fraction in trapezoidalProfile
        default:                       return 1.0;
    }
}

int MotionGenerator::computeJointSteps(const Eigen::VectorXd& q_start, const Eigen::VectorXd& q_end,
                                       ProfileType profile) const {
    const Eigen::VectorXd displacement = (q_end - q_start).cwiseAbs();
    const double peak = profilePeakRate(profile);

    const bool have_joint_limits =
        static_cast<int>(config_.max_joint_vel.size()) == config_.n_dof;

    double t_min = 0.0;
    for (int i = 0; i < config_.n_dof && i < displacement.size(); ++i) {
        const double v_max = have_joint_limits
            ? config_.joint_vel_margin * config_.max_joint_vel[i]
            : config_.max_angular_vel;
        if (v_max > 1e-9)
            t_min = std::max(t_min, peak * displacement(i) / v_max);
    }

    int steps = static_cast<int>(std::ceil(t_min * config_.control_freq));
    return std::max(steps, min_steps_.load(std::memory_order_relaxed));
}

int MotionGenerator::computeCartesianSteps(const Eigen::Isometry3d& T_start, const Eigen::Isometry3d& T_end) const {
    double linear_dist  = (T_end.translation() - T_start.translation()).norm();
    Eigen::AngleAxisd aa(T_start.rotation().transpose() * T_end.rotation());
    double angular_dist = std::abs(aa.angle());

    double t_linear  = linear_dist  / config_.max_linear_vel;
    double t_angular = angular_dist / config_.max_angular_vel;
    int    steps     = static_cast<int>(std::ceil(std::max(t_linear, t_angular) * config_.control_freq));
    return std::max(steps, min_steps_.load(std::memory_order_relaxed));
}

double MotionGenerator::trapezoidalProfile(double t) const {
    constexpr double ramp_fraction = 0.2;
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    double t_ramp = ramp_fraction;
    double v_max  = 1.0 / (1.0 - ramp_fraction);
    double pos    = 0.0;
    if (t < t_ramp) {
        pos = 0.5 * (v_max / t_ramp) * t * t;
    } else if (t < 1.0 - t_ramp) {
        pos = 0.5 * v_max * t_ramp + v_max * (t - t_ramp);
    } else {
        double dt = t - (1.0 - t_ramp);
        pos = 1.0 - 0.5 * (v_max / t_ramp) * (t_ramp - dt) * (t_ramp - dt);
    }
    return std::clamp(pos, 0.0, 1.0);
}

double MotionGenerator::linearProfile(double t) const {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t;
}

double MotionGenerator::minJerkProfile(double t) const {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return 10.0*t*t*t - 15.0*t*t*t*t + 6.0*t*t*t*t*t;
}

double MotionGenerator::applyProfile(double t, ProfileType profile) const {
    switch (profile) {
        case ProfileType::LINEAR:      return linearProfile(t);
        case ProfileType::MINJERK:     return minJerkProfile(t);
        case ProfileType::TRAPEZOIDAL:
        default:                       return trapezoidalProfile(t);
    }
}

void MotionGenerator::planJoint(const Eigen::VectorXd& q_start, const Eigen::VectorXd& q_end,
                                 ProfileType profile) {
    if (q_start.size() != config_.n_dof || q_end.size() != config_.n_dof)
        throw std::invalid_argument("Joint vector size mismatch");

    int n_steps = computeJointSteps(q_start, q_end, profile);
    std::vector<Eigen::VectorXd> waypoints(n_steps);

    for (int i = 0; i < n_steps; ++i) {
        double t = (n_steps > 1) ? static_cast<double>(i) / (n_steps - 1) : 1.0;
        double s = applyProfile(t, profile);
        waypoints[i] = q_start + s * (q_end - q_start);
    }

    std::lock_guard<std::mutex> lock(mtx_);
    space_           = InterpolationSpace::JOINT;
    joint_waypoints_ = std::move(waypoints);
    joint_idx_       = 0;
}

void MotionGenerator::planCartesian(const Eigen::Isometry3d& T_start, const Eigen::Isometry3d& T_end,
                                     ProfileType profile) {
    int n_steps = computeCartesianSteps(T_start, T_end);
    std::vector<Eigen::Isometry3d> waypoints(n_steps);

    Eigen::Quaterniond q_start(T_start.rotation());
    Eigen::Quaterniond q_end(T_end.rotation());

    for (int i = 0; i < n_steps; ++i) {
        double t = (n_steps > 1) ? static_cast<double>(i) / (n_steps - 1) : 1.0;
        double s = applyProfile(t, profile);

        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.translation() = T_start.translation() + s * (T_end.translation() - T_start.translation());
        T.linear()      = q_start.slerp(s, q_end).toRotationMatrix();
        waypoints[i]    = T;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    space_               = InterpolationSpace::CARTESIAN;
    cartesian_waypoints_ = std::move(waypoints);
    cartesian_idx_       = 0;
}

Eigen::VectorXd MotionGenerator::getCurrentJoint() const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (joint_waypoints_.empty()) return Eigen::VectorXd::Zero(config_.n_dof);
    int idx = std::min(joint_idx_, (int)joint_waypoints_.size() - 1);
    return joint_waypoints_[idx];
}

Eigen::Isometry3d MotionGenerator::getCurrentCartesian() const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (cartesian_waypoints_.empty()) return Eigen::Isometry3d::Identity();
    int idx = std::min(cartesian_idx_, (int)cartesian_waypoints_.size() - 1);
    return cartesian_waypoints_[idx];
}

bool MotionGenerator::step() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (space_ == InterpolationSpace::JOINT) {
        cartesian_vel_.setZero();
        if (joint_idx_ < (int)joint_waypoints_.size() - 1) {
            ++joint_idx_;
            return true;
        }
        return false;
    }

    if (cartesian_idx_ < (int)cartesian_waypoints_.size() - 1) {
        const Eigen::Isometry3d& a = cartesian_waypoints_[cartesian_idx_];
        ++cartesian_idx_;
        const Eigen::Isometry3d& b = cartesian_waypoints_[cartesian_idx_];

        const double f = static_cast<double>(config_.control_freq);
        Eigen::AngleAxisd aa(Eigen::Quaterniond(b.rotation()) *
                             Eigen::Quaterniond(a.rotation()).conjugate());
        cartesian_vel_.head<3>() = (b.translation() - a.translation()) * f;
        cartesian_vel_.tail<3>() = aa.axis() * aa.angle() * f;

        // f is the assumed loop rate, so clamp to the plan caps
        const double vl = cartesian_vel_.head<3>().norm();
        if (vl > config_.max_linear_vel)
            cartesian_vel_.head<3>() *= config_.max_linear_vel / vl;
        const double va = cartesian_vel_.tail<3>().norm();
        if (va > config_.max_angular_vel)
            cartesian_vel_.tail<3>() *= config_.max_angular_vel / va;
        return true;
    }

    cartesian_vel_.setZero();
    return false;
}

Eigen::Matrix<double, 6, 1> MotionGenerator::getCurrentCartesianVelocity() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return cartesian_vel_;
}

bool MotionGenerator::isDone() const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (space_ == InterpolationSpace::JOINT)
        return joint_idx_ >= (int)joint_waypoints_.size() - 1;
    return cartesian_idx_ >= (int)cartesian_waypoints_.size() - 1;
}

void MotionGenerator::reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    joint_idx_     = 0;
    cartesian_idx_ = 0;
    cartesian_vel_.setZero();
}
