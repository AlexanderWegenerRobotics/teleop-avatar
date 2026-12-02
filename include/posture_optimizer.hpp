#pragma once

// Nullspace posture reference: searches the elbow orbit for the feasible sample
// closest to a target swivel angle, giving q_ref for the nullspace spring.

#include <array>
#include <functional>
#include <limits>
#include <mutex>
#include <vector>

#include <Eigen/Dense>

#include "common.hpp"
#include "sim_env/model.hpp"   // franka::Frame on both builds

struct PostureConfig {
    bool   enabled           = true;
    double window_rad        = 0.30;   // half-width of the orbit search window
    int    samples           = 7;      // odd; the centre sample is s = 0
    double lead_rad          = 0.15;   // |q_ref - q| cap
    double filter_tau_s      = 0.20;   // first-order filter on the optimum
    double margin_rad        = 0.30;   // posture keeps this far from q_min / q_max
    double sigma_floor       = 0.0;    // smallest singular value of J below which the posture is infeasible, 0 disables
    double swivel_offset_deg = 0.0;    // added to the swivel angle of q0
    double k_height          = 0.0;    // rad of swivel per m of wrist rise above its q0 height (world z)
    double k_lateral         = 0.0;    // rad of swivel per m of wrist lateral offset from q0 (world y)
    std::array<double, 3> side_dir = {0.0, 0.0, 0.0};   // world direction the elbow should favour, zero disables
    double k_side            = 0.0;    // weight of the side term, 0.1 shifts the rest posture ~6 deg

    struct Sphere { franka::Frame frame; Eigen::Vector3d p; double r; };
    struct Box    { Eigen::Vector3d lo, hi; };
    std::vector<Sphere> arm_spheres;
    std::vector<Box>    obstacles;
    double obstacle_d_min  = 0.0;
    double obstacle_d_safe = 0.05;
    double k_obstacle      = 0.0;
};

struct PostureKinematics {
    // base frame
    std::function<Eigen::Isometry3d(franka::Frame, const Vector7&)> pose;
    std::function<Matrix6x7(const Vector7&)> jacobian;
};

struct PostureSnapshot {
    Vector7 q_ref    = Vector7::Zero();
    bool    valid    = false;
    double  s_opt    = 0.0;   // filtered orbit displacement handed to the spring (rad)
    double  cost     = 0.0;   // 1 - e.e* at the chosen sample
    double  margin   = 0.0;   // min joint-limit margin at the chosen sample (rad)
    double  sigma    = 0.0;   // smallest singular value of J at the chosen sample
    bool    feasible = false; // chosen sample satisfies the margins
    double  swivel   = 0.0;   // current swivel angle (rad)
    double  swivel_target = 0.0;
    double  obstacle_dist = std::numeric_limits<double>::infinity();
};

class PostureOptimizer {
public:
    void init(const PostureConfig& cfg, const Vector7& q_min, const Vector7& q_max,
              const Vector7& q0, const Eigen::Matrix3d& R_base, const Eigen::Vector3d& p_base,
              PostureKinematics kin);

    bool enabled() const { return cfg_.enabled && initialised_; }

    void reset(const Vector7& q);

    // state thread
    Vector7 update(const Vector7& q, double dt);

    // control thread
    PostureSnapshot snapshot() const;

    // Elbow angle about the shoulder-wrist axis, measured from world down.
    double swivelAngle(const Vector7& q) const;

private:
    struct ArmGeometry {
        Eigen::Vector3d p_s, p_e, p_w;
        Eigen::Vector3d u;   // shoulder -> wrist, unit
        Eigen::Vector3d e;   // elbow direction perpendicular to u, unit
        Eigen::Vector3d r, t;// swivel reference frame in the plane perpendicular to u
        bool ok = false;
    };
    ArmGeometry geometry(const Vector7& q) const;
    double swivelTarget(const ArmGeometry& g) const;
    double cost(const ArmGeometry& g, double phi_target) const;
    double sideCost(const ArmGeometry& g) const;
    double jointMargin(const Vector7& q) const;
    double obstacleDistance(const Vector7& q) const;
    double obstacleCost(double d) const;
    static double sigmaMin(const Matrix6x7& J);
    Vector7 projectToManifold(const Vector7& q_s, const Eigen::Isometry3d& x_ref) const;

    PostureConfig     cfg_;
    PostureKinematics kin_;
    Vector7 q_min_ = Vector7::Zero(), q_max_ = Vector7::Zero();
    Eigen::Vector3d g_base_ = Eigen::Vector3d(0, 0, -1);   // world down, in base frame
    Eigen::Vector3d side_base_ = Eigen::Vector3d::Zero();   // preferred elbow side, in base frame
    bool            have_side_ = false;
    Eigen::Matrix3d R_base_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_base_ = Eigen::Vector3d::Zero();
    double          phi_home_ = 0.0;
    double          z_home_   = 0.0, y_home_ = 0.0;         // world-frame wrist height / lateral at q0
    bool            initialised_ = false;

    Vector7 v_prev_ = Vector7::Zero();
    bool    have_v_prev_ = false;
    double  s_filt_ = 0.0;

    mutable std::mutex mtx_;
    PostureSnapshot snap_;
};
