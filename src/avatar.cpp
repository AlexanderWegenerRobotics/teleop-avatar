#include "avatar.hpp"
#include "common.hpp"
#include "network/udp_reliable.hpp"
#include "data_logger.hpp"
#include "intention/annotation_msg.hpp"
#include "sim_env/scene_builder.hpp"
#include "twin/config_overlay.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <thread>
#include <chrono>
#include "network/platform_socket.hpp"

Avatar::Avatar(const YAML::Node& config, Role role) : role_(role) {
    YAML::Node sys_config = YAML::LoadFile(config["robot_config"].as<std::string>());

    // twin only: patch ports so avatar and twin can share one robot_config locally
    if (role_ == Role::Twin && config["transmission_overlay"]) {
        applyTwinTransmissionOverlay(sys_config, config["transmission_overlay"].as<std::string>());
        std::cout << "[AVATAR-INFO] Applied twin transmission overlay: "
                  << config["transmission_overlay"].as<std::string>() << std::endl;
    }

    session_id_ = std::to_string(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());

    for (const auto& dev : sys_config["devices"]) {
        if (!dev["enabled"].as<bool>(true)) continue;
        std::string type = dev["type"].as<std::string>();
        std::string name = dev["name"].as<std::string>();

        if (type == "arm") {
            arm_instances.push_back(new ArmControl(dev, session_id_));
            device_records_[name] = DeviceRecord{};
        } else if (type == "head") {
            head_instances.push_back(new HeadControl(dev, session_id_));
            device_records_[name] = DeviceRecord{};
        }
    }

    device_registry_ = std::make_shared<DeviceRegistry>();

    SelfCollisionConfig scp_config;
    if (sys_config["avatar"]["self_collision"]) {
        auto sc = sys_config["avatar"]["self_collision"];
        scp_config.d_min   = sc["d_min"].as<double>(0.04);
        scp_config.alpha   = sc["alpha"].as<double>(1.0);
        scp_config.beta    = sc["beta"].as<double>(0.10);
        scp_config.enabled = sc["enabled"].as<bool>(true);
    }

    for (auto& arm : arm_instances) {
        arm->initSelfCollisionProtection(device_registry_, scp_config);
    }

    if (auto* a = getArm("arm_right")) a->setCollisionImportanceWeight(1.0);
    if (auto* a = getArm("arm_left"))  a->setCollisionImportanceWeight(1.0);

    log_base_dir_ = "../logs";
    if (sys_config["avatar"]["log_dir"]){
        std::cout << "Found log dir" << std::endl;
        log_base_dir_ = sys_config["avatar"]["log_dir"].as<std::string>();
    }
    std::filesystem::create_directories(log_base_dir_);

    int max_index = -1;
    for (const auto& entry : std::filesystem::directory_iterator(log_base_dir_)) {
        if (!entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        bool all_digits = !name.empty() && std::all_of(name.begin(), name.end(), ::isdigit);
        if (!all_digits) continue;
        try {
            int idx = std::stoi(name);
            if (idx > max_index) max_index = idx;
        } catch (...) {}
    }
    if (max_index >= 0) {
        episode_index_ = max_index + 1;
        std::cout << "[AVATAR-INFO]: Resuming from episode " << episode_index_ << std::endl;
    }

    episode_sock_ = socket(AF_INET, SOCK_DGRAM, 0);
#ifdef _WIN32
    DWORD timeout_ms = 1000;
    setsockopt(episode_sock_, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
#else
    struct timeval tv{};
    tv.tv_sec  = 1;
    tv.tv_usec = 0;
    setsockopt(episode_sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif

    if (sys_config["avatar"]["loop_rate_hz"])
        loop_rate_hz_ = sys_config["avatar"]["loop_rate_hz"].as<double>();
    if (loop_rate_hz_ < 1.0) {
        std::cout << "[AVATAR-WARN] loop_rate_hz = " << loop_rate_hz_
                  << " is not usable, falling back to 100." << std::endl;
        loop_rate_hz_ = 100.0;
    }

    // scene objects for the orchestrator
    if (sys_config["avatar"]["scene_objects"]) {
        const auto& so = sys_config["avatar"]["scene_objects"];
        if (so["enabled"].as<bool>(false)) {
            scene_objects_host_ = so["host"].as<std::string>("127.0.0.1");
            scene_objects_port_ = so["port"].as<int>(7200);
            scene_objects_sock_ = socket(AF_INET, SOCK_DGRAM, 0);
            if (scene_objects_sock_ == kInvalidSocket) {
                std::cerr << "[AVATAR-WARN] Failed to create scene objects socket\n";
                scene_objects_port_ = 0;
            } else {
                std::cout << "[AVATAR-INFO] Scene objects -> " << scene_objects_host_ << ":" << scene_objects_port_ << std::endl;
            }
        }
    }

    // pipeline logger episode signaling (fans out to every listed target)
    if (sys_config["avatar"]["pipeline_logger"]) {
        const auto& pl = sys_config["avatar"]["pipeline_logger"];
        if (pl["enabled"].as<bool>(false)) {
            logger_targets_.emplace_back(pl["host"].as<std::string>("127.0.0.1"), pl["port"].as<int>(7100));
            if (pl["extra_targets"])
                for (const auto& t : pl["extra_targets"])
                    logger_targets_.emplace_back(t["host"].as<std::string>("127.0.0.1"), t["port"].as<int>());
            logger_sock_ = socket(AF_INET, SOCK_DGRAM, 0);
            if (logger_sock_ == kInvalidSocket) {
                std::cerr << "[AVATAR-WARN] Failed to create pipeline logger socket\n";
                logger_targets_.clear();
            } else {
                for (const auto& [h, p] : logger_targets_)
                    std::cout << "[AVATAR-INFO] Episode events -> " << h << ":" << p << std::endl;
            }
        }
    }

    // twin telemetry forward, avatar role only
    if (role_ == Role::Avatar && sys_config["avatar"]) {
        twin_telemetry_ = std::make_unique<TelemetryForwarder>(sys_config["avatar"]);
    }

    if (sys_config["avatar"]["transmission"]) {
        UdpReliableConfig cmd_cfg;
        cmd_cfg.transport.remote_ip   = sys_config["avatar"]["transmission"]["remote_ip"].as<std::string>();
        cmd_cfg.transport.remote_port = sys_config["avatar"]["transmission"]["send_port"].as<int>();
        cmd_cfg.transport.bind_port   = sys_config["avatar"]["transmission"]["receive_port"].as<int>();
        cmd_cfg.poll_rate_hz          = sys_config["avatar"]["transmission"]["frequency"].as<int>();
        cmd_channel_ = std::make_unique<UdpReliable>(cmd_cfg);

        cmd_channel_->registerHandler("state_change",[this](const ReliableEnvelope& env, const msgpack::object& payload) {
            std::map<std::string, msgpack::object> fields;
            payload.convert(fields);
            auto it = fields.find("requested_state");
            if (it != fields.end()) {
                cmd_requested_.store(static_cast<SysState>(it->second.as<uint8_t>()));
            }
        });

        cmd_channel_->registerHandler("arm_reset", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            std::map<std::string, msgpack::object> fields;
            payload.convert(fields);
            auto it = fields.find("device");
            if (it == fields.end()) return;
            std::string dev_name = it->second.as<std::string>();

            ArmControl* arm = getArm(dev_name);
            if (!arm) return;

            // reset takes the arm away from whoever held it -> HOLD, but only if authority is in use
            if (arm->getAuthority() != CommandAuthority::UNSET)
                arm->setAuthority(CommandAuthority::HOLD, "arm_reset");

            arm->recovery().requestRecovery(RecoveryTrigger::OPERATOR_RESET, arm->getQ0());

            auto rec_it = device_records_.find(dev_name);
            if (rec_it != device_records_.end())
                rec_it->second.active = false;

            std::cout << "[AVATAR-INFO]: Reset requested for " << dev_name << std::endl;
        });

        cmd_channel_->registerHandler("arm_resume", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            if (reset_all_pending_.load()) return;

            std::map<std::string, msgpack::object> fields;
            payload.convert(fields);
            auto it = fields.find("device");
            if (it == fields.end()) return;
            std::string dev_name = it->second.as<std::string>();

            ArmControl* arm = getArm(dev_name);
            if (!arm || !arm->recovery().isWaitingAck()) return;

            arm->reOrigin();
            arm->recovery().confirmResume();

            auto rec_it = device_records_.find(dev_name);
            if (rec_it != device_records_.end())
                rec_it->second.active = true;

            if (state_ == SysState::ENGAGED) {
                arm->requestState(SysState::ENGAGED);
            }

            std::cout << "[AVATAR-INFO]: Resume confirmed for " << dev_name << std::endl;
        });

        // payload: {authority, source, [device]}; no device = all arms
        cmd_channel_->registerHandler("authority_request", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            std::map<std::string, msgpack::object> fields;
            payload.convert(fields);

            auto auth_it = fields.find("authority");
            if (auth_it == fields.end()) return;
            const uint8_t raw = auth_it->second.as<uint8_t>();
            // unknown value: ignore, don't fall back to a default
            if (raw > static_cast<uint8_t>(CommandAuthority::HOLD)) {
                std::cout << "[AVATAR-WARN]: authority_request with unknown authority "
                          << static_cast<int>(raw) << " ignored" << std::endl;
                return;
            }
            const CommandAuthority requested = static_cast<CommandAuthority>(raw);

            std::string source = "unknown";
            if (auto s_it = fields.find("source"); s_it != fields.end())
                source = s_it->second.as<std::string>();

            if (auto d_it = fields.find("device"); d_it != fields.end()) {
                applyAuthorityRequest(getArm(d_it->second.as<std::string>()), requested, source);
            } else {
                for (ArmControl* arm : arm_instances)
                    applyAuthorityRequest(arm, requested, source);
            }
        });

        cmd_channel_->registerHandler("reset_all", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            std::string reason = "reset_all";
            if (payload.type == msgpack::type::MAP) {
                std::map<std::string, msgpack::object> fields;
                payload.convert(fields);
                auto it = fields.find("reason");
                if (it != fields.end())
                    reason = it->second.as<std::string>();
            }

            // no markEpisodeEnd here, episode_restart or the next state transition closes the episode

            for (auto& arm : arm_instances) {
                arm->recovery().requestRecovery(RecoveryTrigger::OPERATOR_RESET, arm->getQ0());
                auto rec_it = device_records_.find(arm->getDeviceName());
                if (rec_it != device_records_.end())
                    rec_it->second.active = false;
            }

            reset_all_pending_.store(true);

            std::cout << "[AVATAR-INFO]: Global reset requested (" << reason << ")" << std::endl;
        });

        cmd_channel_->registerHandler("annotation", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            AnnotationMsg ann;
            payload.convert(ann);
            if (scene_logger_)
                scene_logger_->writeAnnotation(ann.label, ann.atype, ann.confidence, ann.score, ann.frame_id);
            std::cout << "[AVATAR-INFO]: annotation frame=" << ann.frame_id
                      << " label=" << ann.label
                      << " type=" << static_cast<int>(ann.atype)
                      << " conf=" << ann.confidence << "\n";
        });

        cmd_channel_->registerHandler("episode_restart", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            std::string label = "operator_home";
            if (payload.type == msgpack::type::MAP) {
                std::map<std::string, msgpack::object> fields;
                payload.convert(fields);
                auto it = fields.find("label");
                if (it != fields.end())
                    label = it->second.as<std::string>();
            }
            markEpisodeEnd(label);
            current_episode_cfg_ = requestEpisodeConfig();
            applyEpisodeConfig(current_episode_cfg_);
            startNewEpisodeFolder();
            markEpisodeStart();
            sendEpisodeEvent("episode_start", "");
            for (auto& arm : arm_instances)
                arm->writeEpisodeConfig(current_episode_cfg_.seed, current_episode_cfg_.mode, current_episode_cfg_.color_bin_mapping,
                                        current_episode_cfg_.grid_index, current_episode_cfg_.repeat_index);
            if (intention_recognizer_)
                intention_recognizer_->writeEpisodeConfig(current_episode_cfg_.seed, current_episode_cfg_.mode, current_episode_cfg_.color_bin_mapping,
                                                          current_episode_cfg_.grid_index, current_episode_cfg_.repeat_index);
            std::cout << "[AVATAR-INFO]: Episode restart (" << label << ")" << std::endl;
        });

        // orchestrator HUD readouts, relayed to the interface
        cmd_channel_->registerHandler("policy_status", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            msgpack::sbuffer buf;
            msgpack::pack(buf, payload);
            std::lock_guard<std::mutex> lock(policy_status_mtx_);
            policy_status_buf_.assign(buf.data(), buf.size());
            policy_status_pending_ = true;
        });

        cmd_channel_->registerHandler("gaze_sample", [this](const ReliableEnvelope& env, const msgpack::object& payload) {
            if (!intention_buffer_) return;
            GazeSampleMsg gaze;
            payload.convert(gaze);
            gaze.timestamp_arrival_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
            intention_buffer_->fuseGaze(gaze);
        });
    }

#ifndef WITH_FRANKA
    sim_ = std::make_shared<Simulation>(config, role_);

    YAML::Node sim_config = SceneBuilder::loadMergedSimConfig(config["sim_config"].as<std::string>());

    for (const auto& obj : sim_config["objects"]) {
        if (!obj["role"]) continue;
        const std::string role      = obj["role"].as<std::string>();
        const std::string name      = obj["name"].as<std::string>();
        const std::string body_name = obj["body_name"].as<std::string>("");
        const std::string color     = obj["color"].as<std::string>("");
        const std::string mp        = obj["model_path"].as<std::string>("");
        ObjectDef def;
        def.name        = name;
        def.mujoco_body = name + "_" + body_name;
        def.color       = color;
        def.model_path  = mp;
        def.spare       = obj["spare"] ? obj["spare"].as<bool>(false) : false;
        if (obj["pose"] && obj["pose"]["position"]) {
            auto p = obj["pose"]["position"].as<std::vector<double>>();
            def.fixed_x = p[0]; def.fixed_y = p[1]; def.fixed_z = p[2];
        }
        if (obj["pose"] && obj["pose"]["orientation"]) {
            auto q = obj["pose"]["orientation"].as<std::vector<double>>();
            if (q.size() == 4) {
                def.fixed_qw = q[0]; def.fixed_qx = q[1]; def.fixed_qy = q[2]; def.fixed_qz = q[3];
            }
        }
        if (role == "object") object_defs_.push_back(def);
        else if (role == "bin") bin_defs_.push_back(def);
    }

    // a wrong body_name fails silently downstream, so warn once at startup
    if (const mjModel* m = sim_->mjModelPtr()) {
        for (const auto& def : object_defs_) {
            if (mj_name2id(m, mjOBJ_BODY, def.mujoco_body.c_str()) < 0)
                std::cerr << "[AVATAR-WARN]: object '" << def.name << "': MuJoCo body '"
                          << def.mujoco_body << "' not found -- check body_name in the task config"
                          << " (must be <name>_<body in model_path>). It will not be reset or logged."
                          << std::endl;
        }
    }

    std::unordered_map<std::string, YAML::Node> sim_devs;
    for (const auto& sd : sim_config["devices"])
        sim_devs[sd["name"].as<std::string>()] = YAML::Node(sd);

    std::unordered_map<std::string, YAML::Node> robot_devs;
    for (const auto& rd : sys_config["devices"])
        robot_devs[rd["name"].as<std::string>()] = YAML::Node(rd);

    for (auto& arm : arm_instances) {
        arm->robot->set_simulation(*sim_, sim_devs[arm->getDeviceName()], robot_devs[arm->getDeviceName()]);
        std::string gripper_name = "hand_" + arm->getDeviceName().substr(arm->getDeviceName().find('_') + 1);
        if (sim_devs.count(gripper_name)){
            arm->gripper->set_simulation(*sim_, gripper_name);
        }
    }
    for (auto& head : head_instances)
        head->module->set_simulation(*sim_, sim_devs[head->getDeviceName()]);

    current_episode_cfg_ = requestEpisodeConfig();
    applyEpisodeConfig(current_episode_cfg_);

    for (const auto& dev : sys_config["devices"]) {
        if (!dev["enabled"].as<bool>(true)) continue;
        if (dev["type"].as<std::string>() != "head") continue;
        if (!dev["camera"]) continue;

        auto cam = dev["camera"];
        auto pos = cam["position"].as<std::vector<double>>();
        auto eul = cam["euler_xyz"].as<std::vector<double>>();

        CameraExtrinsics extrinsics;
        extrinsics.position    = Eigen::Vector3d(pos[0], pos[1], pos[2]);
        extrinsics.orientation =
            Eigen::AngleAxisd(eul[2], Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(eul[1], Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(eul[0], Eigen::Vector3d::UnitX());

        CameraIntrinsics intrinsics = sim_->getCameraIntrinsics(cam["name"].as<std::string>());

        IntentionBufferConfig buf_cfg;
        buf_cfg.intrinsics = intrinsics;
        buf_cfg.extrinsics = extrinsics;
        if (dev["base_pose"] && dev["base_pose"]["position"]) {
            auto hp = dev["base_pose"]["position"].as<std::vector<double>>();
            // base_pose is the head root, + link_1 (0.08) + link_2 (0.06) to the tilt joint
            buf_cfg.head_position = Eigen::Vector3d(hp[0], hp[1], hp[2] + 0.08 + 0.06);
        }
        if (cam["gaze_sigma_px"])
            buf_cfg.gaze_sigma_px      = cam["gaze_sigma_px"].as<float>(30.0f);
        if (cam["belief_temperature"])
            buf_cfg.belief_temperature = cam["belief_temperature"].as<float>(1.0f);
        if (cam["rho_ee"])
            buf_cfg.rho_ee             = cam["rho_ee"].as<float>(0.85f);
        if (cam["rho_tgt"])
            buf_cfg.rho_tgt            = cam["rho_tgt"].as<float>(0.95f);

        intention_buffer_ = std::make_unique<IntentionBuffer>(buf_cfg);
        break;
    }

    if (!intention_buffer_ && sys_config["avatar"]["intention"] && sys_config["avatar"]["intention"]["camera"]) {
        auto icfg = sys_config["avatar"]["intention"];
        const std::string cam_name = icfg["camera"].as<std::string>();

        CameraIntrinsics intrinsics = sim_->getCameraIntrinsics(cam_name);
        CameraExtrinsics extrinsics = sim_->getCameraExtrinsics(cam_name);

        IntentionBufferConfig buf_cfg;
        buf_cfg.intrinsics    = intrinsics;
        buf_cfg.extrinsics    = extrinsics;
        buf_cfg.static_camera = true;
        buf_cfg.R_world_cam   = extrinsics.orientation.toRotationMatrix();
        buf_cfg.cam_pos_world = extrinsics.position;

        const int gaze_w = icfg["gaze_image_width"].as<int>(intrinsics.width);
        const int gaze_h = icfg["gaze_image_height"].as<int>(intrinsics.height);
        buf_cfg.gaze_scale_u = gaze_w > 0 ? static_cast<float>(intrinsics.width)  / gaze_w : 1.0f;
        buf_cfg.gaze_scale_v = gaze_h > 0 ? static_cast<float>(intrinsics.height) / gaze_h : 1.0f;

        if (icfg["gaze_sigma_px"])
            buf_cfg.gaze_sigma_px      = icfg["gaze_sigma_px"].as<float>(30.0f);
        if (icfg["belief_temperature"])
            buf_cfg.belief_temperature = icfg["belief_temperature"].as<float>(1.0f);
        if (icfg["rho_ee"])
            buf_cfg.rho_ee             = icfg["rho_ee"].as<float>(0.85f);
        if (icfg["rho_tgt"])
            buf_cfg.rho_tgt            = icfg["rho_tgt"].as<float>(0.95f);

        intention_buffer_ = std::make_unique<IntentionBuffer>(buf_cfg);
        intention_static_camera_ = true;

        std::cout << "[AVATAR-INFO] intention: static camera '" << cam_name << "' "
                  << intrinsics.width << "x" << intrinsics.height
                  << ", gaze scale " << buf_cfg.gaze_scale_u << " x " << buf_cfg.gaze_scale_v << std::endl;
    }

    if (intention_buffer_) {
        IntentionRecognizerConfig rec_cfg;
        rec_cfg.log_path   = log_base_dir_ + "/intention_log.csv";
        rec_cfg.session_id = session_id_;
        intention_recognizer_ = std::make_unique<IntentionRecognizer>(rec_cfg);

        intention_buffer_->setCallback([this](const IntentionSample& s) {
            if (intention_recognizer_) intention_recognizer_->push(s);
        });
    }

    writeCameraParams();

    // reconciler, twin role only (needs sim_)
    if (role_ == Role::Twin) {
        if (!config["reconciler_config"])
            throw std::runtime_error("role: twin requires twin_config.reconciler_config in config.yaml");
        YAML::Node reconciler_yaml = YAML::LoadFile(config["reconciler_config"].as<std::string>());
        ReconcilerConfig rcfg = ReconcilerConfig::load(reconciler_yaml);
        reconciler_ = std::make_unique<Reconciler>(rcfg, sim_.get());
        reconciler_logger_ = std::make_unique<DataLogger<ReconcilerLogEntry>>(
            "../log/reconciler_log.csv", reconcilerLogHeader, reconcilerLogRow, session_id_);
        std::cout << "[AVATAR-INFO]: Reconciler constructed (role: twin)" << std::endl;
    }
#else
    if (role_ == Role::Twin) {
        throw std::runtime_error(
            "role: twin requires a build with Simulation available (i.e. not WITH_FRANKA). "
            "This binary was compiled WITH_FRANKA (real-hardware avatar build).");
    }
#endif
}

Avatar::~Avatar() {
    bRunning = false;
    if (episode_announce_thread_.joinable()) episode_announce_thread_.join();
    if (episode_sock_       != kInvalidSocket) close_socket(episode_sock_);
    if (logger_sock_        != kInvalidSocket) close_socket(logger_sock_);
    if (scene_objects_sock_ != kInvalidSocket) close_socket(scene_objects_sock_);
}

void Avatar::start(){
    if (cmd_channel_) cmd_channel_->start();
    if (reconciler_) reconciler_->start();
    if (reconciler_logger_) { reconciler_logger_->start(); reconciler_logger_->enable(true); }
    for(const auto& head : head_instances){
        head->start();
    }
    for(const auto& arm : arm_instances){
        arm->start();
    }
    std::cout << "[AVATAR-INFO]: All devices started" << std::endl;

    startNewEpisodeFolder();
    markEpisodeStart();
    for (auto& arm : arm_instances)
        arm->writeEpisodeConfig(current_episode_cfg_.seed, current_episode_cfg_.mode,
                                current_episode_cfg_.color_bin_mapping,
                                current_episode_cfg_.grid_index, current_episode_cfg_.repeat_index);
    if (intention_recognizer_)
        intention_recognizer_->writeEpisodeConfig(current_episode_cfg_.seed,
                                                  current_episode_cfg_.mode,
                                                  current_episode_cfg_.color_bin_mapping,
                                                  current_episode_cfg_.grid_index,
                                                  current_episode_cfg_.repeat_index);

    // Repeat the running episode's start once a second for as long as the avatar runs, so anything started late
    // (interface, local orchestrator, streamer) still logs into the right folder. Receivers drop repeats of the
    // episode they already write. The first 5 s cover the gap until the control loop sets bRunning.
    episode_announce_thread_ = std::thread([this]{
        for (int tick = 1; ; ++tick) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (tick > 50 && !bRunning) break;
            if (tick % 10 != 5) continue;
            bool open;
            { std::lock_guard<std::mutex> lock(episode_mtx_); open = episode_open_; }
            if (open) sendEpisodeEvent("episode_start", "");
        }
    });

    // loop rate = orchestrator tick rate
    std::cout << "[AVATAR-INFO] loop rate " << loop_rate_hz_ << " Hz" << std::endl;
    const auto control_period = std::chrono::duration_cast<std::chrono::high_resolution_clock::duration>(
        std::chrono::duration<double>(1.0 / loop_rate_hz_));
	auto next_control_time = std::chrono::high_resolution_clock::now();
    uint64_t tick_id = 0;

    auto loop_start_time = std::chrono::high_resolution_clock::now();

    SysState prev_state = SysState::IDLE;
    SysState prev_cmd_state = cmd_requested_.load();
    auto abortRecoveries = [this]() {
        bool any = reset_all_pending_.exchange(false);
        for (auto& arm : arm_instances)
            any = arm->recovery().abort() || any;
        if (any) std::cout << "[AVATAR-INFO]: Stop requested, arm recovery aborted." << std::endl;
    };
    state_ = SysState::IDLE;
    if (cmd_channel_) cmd_channel_->setState(SysState::IDLE);
    auto last_heartbeat = std::chrono::steady_clock::now();
    auto start_time = std::chrono::steady_clock::now();
    if (cmd_channel_) cmd_channel_->resetAliveTimer();
    bRunning = true;
   
    while(bRunning){
        // apply reconciler correction before anything touches sim state
        if (reconciler_) reconciler_->applyPendingCorrection();

        SysState cmd_state = cmd_requested_.load();
        if ((cmd_state == SysState::IDLE || cmd_state == SysState::STOP) && cmd_state != prev_cmd_state)
            abortRecoveries();
        prev_cmd_state = cmd_state;

        if (cmd_channel_ && !cmd_channel_->isAlive()) {
            if (state_ != SysState::IDLE && state_ != SysState::OFFLINE) {
                std::cout << "[AVATAR-WARN]: Operator connection lost, reverting to IDLE." << std::endl;
                abortRecoveries();
                requestAllDevices(SysState::IDLE);
                state_ = SysState::IDLE;
                cmd_requested_.store(SysState::IDLE);
                cmd_channel_->setState(SysState::IDLE);
            }
        } else {
            updateStateMachine(cmd_state);
        }

        processRecoveryNotifications();
        processResetAllCompletion();

        if (state_ != prev_state && cmd_channel_) {
            cmd_channel_->setState(state_);
        }
        prev_state = state_;

        auto now = std::chrono::steady_clock::now();
        if (cmd_channel_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_heartbeat).count() >= 500) {
            msgpack::sbuffer buf;
            msgpack::pack(buf, std::map<std::string, int64_t>{{"uptime_ms", std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count()}});
            cmd_channel_->send("heartbeat", buf, false);
            last_heartbeat = now;
        }

        // avatar role: forward joint telemetry to the twin
        if (twin_telemetry_ && twin_telemetry_->enabled()) sendTwinTelemetry();

        #ifndef WITH_FRANKA
            for (auto& arm : arm_instances) {
                Eigen::Isometry3d T = arm->getTargetPose();
                std::string dev = arm->getDeviceName();
                std::string side = dev.substr(dev.find('_') + 1);
                sim_->setFramePose("target_" + side + "_frame", T.translation(), Eigen::Quaterniond(T.rotation()), 0.107);

                T = arm->getRawTargetPose();
                sim_->setFramePose("target_raw_" + side + "_frame", T.translation(), Eigen::Quaterniond(T.rotation()), 0.107);
            }

            // twin role: push own state + ctrl to the reconciler buffer, order arm_left then arm_right
            if (reconciler_) {
                double q[kTwinDof] = {}, dq[kTwinDof] = {}, ctrl[kTwinDof] = {};
                static const std::array<std::string, 2> kTwinDevices{"arm_left", "arm_right"};
                for (size_t d = 0; d < kTwinDevices.size(); ++d) {
                    DeviceState ds = sim_->getDeviceState(kTwinDevices[d]);
                    std::vector<double> c = sim_->getDeviceCtrl(kTwinDevices[d]);
                    for (size_t i = 0; i < ds.q.size()  && i < 7; ++i) q [d * 7 + i] = ds.q[i];
                    for (size_t i = 0; i < ds.dq.size() && i < 7; ++i) dq[d * 7 + i] = ds.dq[i];
                    for (size_t i = 0; i < c.size()      && i < 7; ++i) ctrl[d * 7 + i] = c[i];
                }
                uint64_t t_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
                reconciler_->pushTwinState(t_ns, q, dq, ctrl);

                // log reconciler stats; flat packets_received = telemetry stopped
                if (reconciler_logger_) {
                    Reconciler::Stats st = reconciler_->getStats();
                    ReconcilerLogEntry rl{};
                    rl.time                = std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - loop_start_time).count();
                    rl.wall_clock_ns       = t_ns;
                    rl.innovation_norm_rad = st.last_innovation_norm_rad;
                    rl.measured_d_f_s      = st.measured_d_f_s;
                    rl.measured_d_b_s      = st.measured_d_b_s;
                    rl.regime              = static_cast<uint8_t>(st.last_regime);
                    rl.hard_resync_count   = st.hard_resync_count;
                    rl.packets_received    = st.packets_received;
                    reconciler_logger_->write(rl);
                }
            }

            // outside the intention_buffer_ block so it runs without intention recognition too
            publishAuthorityChanges();
            relayPolicyStatus();

            if (intention_buffer_ || scene_objects_port_ != 0) {
                StateSnapshot snap;
                snap.frame_id    = sim_->getFrameId();
                snap.tick_id     = tick_id;
                snap.timestamp_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count());

                for (auto& arm : arm_instances) {
                    std::string side = arm->getDeviceName().substr(arm->getDeviceName().find('_') + 1);
                    if (side == "left")  snap.T_ee_left  = arm->getTargetPose();
                    if (side == "right") snap.T_ee_right = arm->getTargetPose();
                }

                snap.gripper_left  = static_cast<float>(sim_->getGripperWidth("hand_left"));
                snap.gripper_right = static_cast<float>(sim_->getGripperWidth("hand_right"));

                if (intention_buffer_ && !intention_static_camera_) {
                    DeviceState head_state = sim_->getDeviceState("head");
                    if (head_state.q.size() >= 2) {
                        snap.head_pan  = static_cast<float>(head_state.q[0]);
                        snap.head_tilt = static_cast<float>(head_state.q[1]);
                    }
                }

                for (const auto& so : current_episode_cfg_.objects) {
                    auto it = std::find_if(object_defs_.begin(), object_defs_.end(),
                        [&](const ObjectDef& d){ return d.name == so.name; });
                    if (it == object_defs_.end()) continue;
                    Eigen::Vector3d p; Eigen::Quaterniond q;
                    if (!sim_->getFreeBodyPose(it->mujoco_body, p, q)) continue;
                    ObjectSlot s;
                    s.name    = so.name;
                    s.type    = SlotType::PICK_OBJ;
                    s.T_world = Eigen::Isometry3d::Identity();
                    s.T_world.translation() = p;
                    s.T_world.linear()      = q.toRotationMatrix();
                    snap.slots.push_back(std::move(s));
                }

                for (const auto& bin : bin_defs_) {
                    Eigen::Vector3d p; Eigen::Quaterniond q;
                    if (!sim_->getFreeBodyPose(bin.mujoco_body, p, q)) {
                        p = Eigen::Vector3d(bin.fixed_x, bin.fixed_y, bin.fixed_z);
                        q = Eigen::Quaterniond::Identity();
                    }
                    ObjectSlot s;
                    s.name         = bin.name;
                    s.type         = SlotType::PLACE_POSE;
                    s.T_world      = Eigen::Isometry3d::Identity();
                    s.T_world.translation() = p;
                    s.T_world.linear()      = q.toRotationMatrix();
                    // half-extents of plastic_box_blue.xml, m
                    s.half_extents = Eigen::Vector3d(0.093, 0.078, 0.040);
                    snap.slots.push_back(std::move(s));
                }

                if (intention_buffer_) intention_buffer_->snapshot(snap);
                sendSceneObjects(snap);
            }

            if (scene_logger_) {
                auto now_scene = std::chrono::system_clock::now();
                double t = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - loop_start_time).count();
                SceneLogEntry entry{};
                entry.time          = t;
                entry.wall_clock_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        now_scene.time_since_epoch()).count());
                entry.mode = current_episode_cfg_.mode;
                entry.seed = current_episode_cfg_.seed;

                for (size_t i = 0; i < object_defs_.size() && i < SceneLogEntry::MAX_OBJECTS; ++i) {
                    Eigen::Vector3d p; Eigen::Quaterniond q;
                    if (sim_->getFreeBodyPose(object_defs_[i].mujoco_body, p, q)) {
                        entry.object_pos [i] = {p.x(), p.y(), p.z()};
                        entry.object_quat[i] = {q.w(), q.x(), q.y(), q.z()};
                    }
                    entry.object_names[i] = object_defs_[i].name;

                    // spawn params from episode config
                    auto cfg_it = std::find_if(
                        current_episode_cfg_.objects.begin(),
                        current_episode_cfg_.objects.end(),
                        [&](const SpawnedObject& so){ return so.name == object_defs_[i].name; });
                    if (cfg_it != current_episode_cfg_.objects.end()) {
                        entry.object_colors[i]    = cfg_it->color;
                        entry.object_spawn_yaw[i] = cfg_it->yaw;
                        entry.object_scale[i]     = cfg_it->scale;
                    }
                }
                entry.n_objects = static_cast<int>(std::min(object_defs_.size(),
                    static_cast<size_t>(SceneLogEntry::MAX_OBJECTS)));

                for (size_t i = 0; i < bin_defs_.size() && i < SceneLogEntry::MAX_BINS; ++i) {
                    Eigen::Vector3d p; Eigen::Quaterniond q;
                    if (!sim_->getFreeBodyPose(bin_defs_[i].mujoco_body, p, q)) {
                        p = Eigen::Vector3d(bin_defs_[i].fixed_x, bin_defs_[i].fixed_y, bin_defs_[i].fixed_z);
                        q = Eigen::Quaterniond::Identity();
                    }
                    entry.bin_pos [i] = {p.x(), p.y(), p.z()};
                    entry.bin_quat[i] = {q.w(), q.x(), q.y(), q.z()};
                    entry.bin_names[i] = bin_defs_[i].name;
                }
                entry.n_bins = static_cast<int>(std::min(bin_defs_.size(),
                    static_cast<size_t>(SceneLogEntry::MAX_BINS)));

#ifndef WITH_FRANKA
                for (int i = 0; i < 3; ++i) {
                    entry.light_main_pos[i]           = current_episode_cfg_.lighting.main_pos[i];
                    entry.light_main_diffuse[i]       = current_episode_cfg_.lighting.main_diffuse[i];
                    entry.light_main_specular[i]      = current_episode_cfg_.lighting.main_specular[i];
                    entry.light_fill_diffuse[i]       = current_episode_cfg_.lighting.fill_diffuse[i];
                    entry.light_headlight_diffuse[i]  = current_episode_cfg_.lighting.headlight_diffuse[i];
                    entry.light_headlight_ambient[i]  = current_episode_cfg_.lighting.headlight_ambient[i];
                }
#endif

                scene_logger_->write(entry);
            }
        #endif

        ++tick_id;
        next_control_time += control_period;
        std::this_thread::sleep_until(next_control_time);
    }
}

void Avatar::stop(){
    bRunning = false;
    if (episode_announce_thread_.joinable()) episode_announce_thread_.join();
    if (reconciler_) reconciler_->stop();
    if (reconciler_logger_) reconciler_logger_->stop();
    if (intention_recognizer_) intention_recognizer_->stop();
    if (scene_logger_) {
        scene_logger_->enable(false);
        scene_logger_->stop();
    }
    for(const auto& head : head_instances){
        head->stop();
    }
    for(const auto& arm : arm_instances){
        arm->stop();
    }
    if (cmd_channel_) cmd_channel_->stop();
}

ArmControl* Avatar::getArm(const std::string& name) {
    for (auto& arm : arm_instances)
        if (arm->getDeviceName() == name) return arm;
    return nullptr;
}

void Avatar::applyAuthorityRequest(ArmControl* arm, CommandAuthority requested, const std::string& source) {
    if (!arm) return;

    const bool from_operator = (source == "operator");
    if (requested != CommandAuthority::HOLD && !from_operator
        && arm->getAuthority() == CommandAuthority::HUMAN) {
        std::cout << "[AVATAR-INFO]: " << arm->getDeviceName() << " refused "
                  << toString(requested) << " from " << source
                  << " -- operator holds HUMAN" << std::endl;
        return;
    }

    arm->setAuthority(requested, source);
}

void Avatar::markEpisodeStart() {
    for (auto& arm : arm_instances)  arm->markEpisodeStart();
    for (auto& head : head_instances) head->markEpisodeStart();
    if (scene_logger_) scene_logger_->markEpisodeStart();
    if (intention_recognizer_) intention_recognizer_->markEpisodeStart();
}

void Avatar::markEpisodeEnd(const std::string& reason) {
    for (auto& arm : arm_instances)  arm->markEpisodeEnd(reason);
    for (auto& head : head_instances) head->markEpisodeEnd(reason);
    if (scene_logger_) scene_logger_->markEpisodeEnd(reason);
    if (intention_recognizer_) intention_recognizer_->markEpisodeEnd(reason);
    { std::lock_guard<std::mutex> lock(episode_mtx_); episode_open_ = false; }
    sendEpisodeEvent("episode_end", reason);
}

void Avatar::sendEpisodeEvent(const std::string& type, const std::string& reason) {
    if (logger_sock_ == kInvalidSocket || logger_targets_.empty()) return;
    EpisodeEventMsg msg;
    msg.type          = type;
    msg.session_id    = session_id_;
    msg.reason        = reason;
    {
        std::lock_guard<std::mutex> lock(episode_mtx_);
        msg.episode_index = current_episode_idx_;
        msg.log_dir       = current_episode_folder_;
    }
    if (msg.episode_index < 0) return;
    msgpack::sbuffer buf;
    msgpack::pack(buf, msg);
    for (const auto& [host, port] : logger_targets_) {
        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_port   = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, host.c_str(), &dst.sin_addr);
        sendto(logger_sock_, buf.data(), static_cast<int>(buf.size()), 0,
               reinterpret_cast<sockaddr*>(&dst), sizeof(dst));
    }
}

void Avatar::sendSceneObjects(const StateSnapshot& snap) {
    if (scene_objects_sock_ == kInvalidSocket || scene_objects_port_ == 0) return;
    SceneObjectsMsg msg;
    msg.frame_id     = snap.frame_id;
    msg.tick_id      = snap.tick_id;
    msg.timestamp_ns = snap.timestamp_ns;
    msg.slots.reserve(snap.slots.size());
    for (const auto& s : snap.slots) {
        SceneObjectSlot slot;
        slot.name = s.name;
        slot.type = static_cast<uint8_t>(s.type);
        const auto& p = s.T_world.translation();
        Eigen::Quaterniond q(s.T_world.linear());
        slot.position   = {static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())};
        slot.quaternion = {static_cast<float>(q.w()), static_cast<float>(q.x()), static_cast<float>(q.y()), static_cast<float>(q.z())};
        slot.half_extents = {static_cast<float>(s.half_extents.x()), static_cast<float>(s.half_extents.y()), static_cast<float>(s.half_extents.z())};
        msg.slots.push_back(std::move(slot));
    }
    for (const ArmControl* arm : arm_instances)
        msg.authority[arm->getDeviceName()] = static_cast<uint8_t>(arm->getAuthority());
    msg.state     = static_cast<uint8_t>(state_.load());
    msg.head_pan  = snap.head_pan;
    msg.head_tilt = snap.head_tilt;
    msgpack::sbuffer buf;
    msgpack::pack(buf, msg);
    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port   = htons(static_cast<uint16_t>(scene_objects_port_));
    inet_pton(AF_INET, scene_objects_host_.c_str(), &dst.sin_addr);
    sendto(scene_objects_sock_, buf.data(), static_cast<int>(buf.size()), 0,
           reinterpret_cast<sockaddr*>(&dst), sizeof(dst));
}

void Avatar::sendTwinTelemetry() {
    if (!twin_telemetry_) return;

    TwinTelemetryMsg msg{};
    msg.header.timestamp_ns = timestamp_ns();  // sample time t_s
    msg.header.state        = state_.load();
    msg.header.device_id    = DeviceId::AVATAR;

    if (ArmControl* left = getArm("arm_left")) {
        Vector7 q, dq;
        left->getJointState(q, dq);
        for (int i = 0; i < 7; ++i) {
            msg.q_left[i]  = static_cast<float>(q[i]);
            msg.dq_left[i] = static_cast<float>(dq[i]);
        }
        msg.valid_left = 1;
    }
    if (ArmControl* right = getArm("arm_right")) {
        Vector7 q, dq;
        right->getJointState(q, dq);
        for (int i = 0; i < 7; ++i) {
            msg.q_right[i]  = static_cast<float>(q[i]);
            msg.dq_right[i] = static_cast<float>(dq[i]);
        }
        msg.valid_right = 1;
    }

    twin_telemetry_->maybeSend(msg);
}

void Avatar::processRecoveryNotifications() {
    if (!cmd_channel_) return;
    for (auto& arm : arm_instances) {
        if (arm->recovery().needsNotification()) {
            sendDeviceEvent(arm->getDeviceName(), "reset_complete");
            arm->recovery().clearNotification();
        }
    }
}

Avatar::EpisodeConfig Avatar::requestEpisodeConfig() {
    sockaddr_in server_addr{};
    server_addr.sin_family = AF_INET;
    server_addr.sin_port   = htons(9100);
    inet_pton(AF_INET, "127.0.0.1", &server_addr.sin_addr);

    msgpack::sbuffer req_buf;
    msgpack::pack(req_buf, std::map<std::string, std::string>{{"type", "request_episode_config"}});
    sendto(episode_sock_, req_buf.data(), static_cast<int>(req_buf.size()), 0,
           reinterpret_cast<sockaddr*>(&server_addr), static_cast<int>(sizeof(server_addr)));

    char recv_buf[8192];
    socklen_t addr_len = static_cast<socklen_t>(sizeof(server_addr));
    ssize_t n = recvfrom(episode_sock_, recv_buf, static_cast<int>(sizeof(recv_buf)), 0,
                         reinterpret_cast<sockaddr*>(&server_addr), &addr_len);

    EpisodeConfig cfg{};
    cfg.mode = 0;
    for (const auto& def : object_defs_) {
        SpawnedObject so;
        so.name       = def.name;
        so.color      = def.color;
        so.model_path = def.model_path;
        so.x = def.fixed_x; so.y = def.fixed_y; so.z = def.fixed_z;
        so.has_quat = true;
        so.qw = def.fixed_qw; so.qx = def.fixed_qx; so.qy = def.fixed_qy; so.qz = def.fixed_qz;
        (def.spare ? cfg.parked : cfg.objects).push_back(so);
    }

    if (n <= 0) {
        std::cerr << "[AVATAR-WARN]: Episode config server unreachable, using defaults" << std::endl;
        return cfg;
    }

    try {
        auto oh = msgpack::unpack(recv_buf, n);
        auto root = oh.get();
        std::map<std::string, msgpack::object> fields;
        root.convert(fields);

        cfg.seed = fields.at("seed").as<int>();
        cfg.mode = fields.at("mode").as<int>();
        cfg.color_bin_mapping = fields.at("color_bin_mapping").as<std::string>();
        if (fields.count("grid_index"))   cfg.grid_index   = fields.at("grid_index").as<int>();
        if (fields.count("repeat_index")) cfg.repeat_index = fields.at("repeat_index").as<int>();

        auto parseObject = [](const msgpack::object& item) {
            std::map<std::string, msgpack::object> o;
            item.convert(o);
            SpawnedObject so;
            so.name       = o.at("name").as<std::string>();
            so.color      = o.at("color").as<std::string>();
            so.model_path = o.at("model_path").as<std::string>();
            so.x          = o.at("x").as<double>();
            so.y          = o.at("y").as<double>();
            so.z          = o.at("z").as<double>();
            so.yaw        = o.count("yaw")   ? o.at("yaw").as<double>()   : 0.0;
            so.scale      = o.count("scale") ? o.at("scale").as<double>() : 1.0;
            if (o.count("quat")) {
                auto q = o.at("quat").as<std::vector<double>>();
                if (q.size() == 4) {
                    so.has_quat = true;
                    so.qw = q[0]; so.qx = q[1]; so.qy = q[2]; so.qz = q[3];
                }
            }
            return so;
        };

        cfg.objects.clear();
        for (const auto& item : fields.at("objects").as<std::vector<msgpack::object>>())
            cfg.objects.push_back(parseObject(item));

        if (fields.count("parked")) {
            cfg.parked.clear();
            for (const auto& item : fields.at("parked").as<std::vector<msgpack::object>>())
                cfg.parked.push_back(parseObject(item));
        }

#ifndef WITH_FRANKA
        // lighting randomized from seed, server values override
        cfg.lighting.randomize(cfg.seed);

        if (fields.count("lighting")) {
            std::map<std::string, msgpack::object> lmap;
            fields.at("lighting").convert(lmap);
            auto parseArr = [&](const char* key, float* out) {
                auto vals = lmap.at(key).as<std::vector<float>>();
                for (int i = 0; i < 3 && i < (int)vals.size(); ++i) out[i] = vals[i];
            };
            parseArr("main_pos",           cfg.lighting.main_pos);
            parseArr("main_diffuse",       cfg.lighting.main_diffuse);
            parseArr("main_specular",      cfg.lighting.main_specular);
            parseArr("fill_diffuse",       cfg.lighting.fill_diffuse);
            if (lmap.count("headlight_diffuse")) parseArr("headlight_diffuse", cfg.lighting.headlight_diffuse);
            if (lmap.count("headlight_ambient")) parseArr("headlight_ambient", cfg.lighting.headlight_ambient);
            if (lmap.count("main_target"))       parseArr("main_target",       cfg.lighting.main_target);
        }
#endif
    } catch (const std::exception& e) {
        std::cerr << "[AVATAR-WARN]: Failed to parse episode config: " << e.what() << std::endl;
    }

    return cfg;
}

void Avatar::startNewEpisodeFolder() {
    char idx_buf[8];
    const int idx = episode_index_++;
    std::snprintf(idx_buf, sizeof(idx_buf), "%03d", idx);
    std::string folder = log_base_dir_ + "/" + std::string(idx_buf);
    std::filesystem::create_directories(folder);
    {
        std::lock_guard<std::mutex> lock(episode_mtx_);
        current_episode_idx_ = idx;
        episode_open_ = true;
        // absolute path so the pipeline process can use it directly
        current_episode_folder_ = std::filesystem::absolute(folder).string();
    }

    for (auto& arm : arm_instances) {
        std::string path = folder + "/" + arm->getDeviceName() + ".csv";
        arm->restartLogger(path);
    }
#ifndef WITH_FRANKA
    if (sim_) sim_->restartWrenchTruthLoggers(folder);
#endif
    for (auto& head : head_instances) {
        std::string path = folder + "/" + head->getDeviceName() + ".csv";
        head->restartLogger(path);
    }

    if (scene_logger_) {
        scene_logger_->stop();
        scene_logger_.reset();
    }
    scene_logger_ = std::make_unique<DataLogger<SceneLogEntry>>(
        folder + "/scene.csv", sceneLogHeader, sceneLogRow, session_id_);
    scene_logger_->start();
    scene_logger_->enable(true);

    if (intention_recognizer_)
        intention_recognizer_->restartLogger(folder + "/intention_log.csv");

    std::cout << "[AVATAR-INFO]: New episode folder: " << folder << std::endl;
}

void Avatar::applyEpisodeConfig(const EpisodeConfig& cfg) {
    std::cout << "[AVATAR-INFO]: Episode config seed=" << cfg.seed
              << " mode=" << (cfg.mode == 0 ? "unimanual" : "bimanual")
              << " n_objects=" << cfg.objects.size()
              << " parked=" << cfg.parked.size() << std::endl;

#ifndef WITH_FRANKA
    sim_->setLighting(cfg.lighting);

    std::vector<Simulation::FreeBodyPose> poses;
    auto toQuat = [](const SpawnedObject& so) {
        return so.has_quat
            ? Eigen::Quaterniond(so.qw, so.qx, so.qy, so.qz).normalized()
            : Eigen::Quaterniond(Eigen::AngleAxisd(so.yaw, Eigen::Vector3d::UnitZ()));
    };
    for (const auto* list : {&cfg.objects, &cfg.parked}) {
        for (const auto& so : *list) {
            auto it = std::find_if(object_defs_.begin(), object_defs_.end(),
                [&](const ObjectDef& d){ return d.name == so.name; });
            if (it == object_defs_.end()) continue;
            poses.push_back({it->mujoco_body, Eigen::Vector3d(so.x, so.y, so.z), toQuat(so)});
        }
    }
    sim_->setFreeBodyPoses(poses);

    for (const auto& so : cfg.objects) {
        auto it = std::find_if(object_defs_.begin(), object_defs_.end(),
            [&](const ObjectDef& d){ return d.name == so.name; });
        if (it == object_defs_.end()) continue;
        sim_->setBodyScale(it->mujoco_body, so.scale);
        std::cout << "[AVATAR-INFO]:   " << so.name << " (" << so.color
                  << ") -> (" << so.x << "," << so.y << "," << so.z
                  << ") yaw=" << so.yaw << " scale=" << so.scale << std::endl;
    }
    for (const auto& so : cfg.parked) {
        auto it = std::find_if(object_defs_.begin(), object_defs_.end(),
            [&](const ObjectDef& d){ return d.name == so.name; });
        if (it == object_defs_.end()) continue;
        sim_->setBodyScale(it->mujoco_body, 1.0);
    }
#endif
}

void Avatar::processResetAllCompletion() {
    if (!reset_all_pending_.load()) return;

    for (auto& arm : arm_instances) {
        if (!arm->recovery().isWaitingAck()) return;
    }

    for (auto& arm : arm_instances) {
        arm->reOrigin();
        arm->recovery().confirmResume();
        auto rec_it = device_records_.find(arm->getDeviceName());
        if (rec_it != device_records_.end())
            rec_it->second.active = true;
    }

    state_ = SysState::ENGAGED;
    cmd_requested_.store(SysState::ENGAGED);
    if (cmd_channel_) cmd_channel_->setState(SysState::ENGAGED);
    requestAllDevices(SysState::ENGAGED);

    reset_all_pending_.store(false);

    std::cout << "[AVATAR-INFO]: Global reset complete, awaiting engagement." << std::endl;
}

void Avatar::publishAuthorityChanges() {
    if (!cmd_channel_) return;
    for (ArmControl* arm : arm_instances) {
        const std::string dev = arm->getDeviceName();
        const CommandAuthority now = arm->getAuthority();

        auto it = published_authority_.find(dev);
        if (it != published_authority_.end() && it->second == now) continue;
        published_authority_[dev] = now;

        // packed by hand since values have different types
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(&buf);
        pk.pack_map(2);
        pk.pack(std::string("device"));    pk.pack(dev);
        pk.pack(std::string("authority")); pk.pack(static_cast<uint8_t>(now));
        cmd_channel_->send("authority_state", buf, true);
    }
}

void Avatar::relayPolicyStatus() {
    if (!cmd_channel_) return;
    msgpack::sbuffer buf;
    {
        std::lock_guard<std::mutex> lock(policy_status_mtx_);
        if (!policy_status_pending_) return;
        buf.write(policy_status_buf_.data(), policy_status_buf_.size());
        policy_status_pending_ = false;
    }
    cmd_channel_->send("policy_status", buf, false);
}

void Avatar::sendDeviceEvent(const std::string& device, const std::string& event) {
    msgpack::sbuffer buf;
    msgpack::pack(buf, std::map<std::string, std::string>{{"device", device}, {"event", event}});
    cmd_channel_->send("device_event", buf, true);
}

void Avatar::updateStateMachine(SysState cmd_state){
    if (reset_all_pending_.load()) return;

    // leaving ENGAGED by any route parks every arm in HOLD, so operator re-hands them deliberately
    const SysState state_before = state_.load();

    if(cmd_state == SysState::STOP){
        state_ = SysState::STOP;
    }
    switch (state_) {
        case SysState::IDLE:
            if(cmd_state == SysState::HOMING){
                requestAllDevices(SysState::HOMING);
                state_ = SysState::HOMING;
                std::cout << "[AVATAR-INFO]: Homing." << std::endl;
            }
            break;

        case SysState::HOMING:
            if(cmd_state == SysState::IDLE){
                requestAllDevices(SysState::IDLE);
                state_ = SysState::IDLE;
            }
            else if(allInState(SysState::AWAITING)){
                state_ = SysState::AWAITING;
                std::cout << "[AVATAR-INFO]: Awaiting engagement." << std::endl;
            }
            break;

        case SysState::AWAITING:
            if(cmd_state == SysState::IDLE){
                requestAllDevices(SysState::IDLE);
                state_ = SysState::IDLE;
            }
            else if(cmd_state == SysState::ENGAGED && allInState(SysState::AWAITING)){
                requestAllDevices(SysState::ENGAGED);
                state_ = SysState::ENGAGED;
                std::cout << "[AVATAR-INFO]: Engage system." << std::endl;
            }
            break;

        case SysState::ENGAGED:
            if(cmd_state == SysState::IDLE){
                requestAllDevices(SysState::IDLE);
                state_ = SysState::IDLE;
                if (scene_logger_) scene_logger_->enable(false);
                markEpisodeEnd("operator_idle");
                std::cout << "[AVATAR-INFO]: Switch engage -> idle." << std::endl;
            }
            else if(cmd_state == SysState::PAUSED){
                requestAllDevices(SysState::PAUSED);
                state_ = SysState::PAUSED;
                if (scene_logger_) scene_logger_->enable(false);
                markEpisodeEnd("operator_pause");
                std::cout << "[AVATAR-INFO]: Switch engage -> pause." << std::endl;
            }
            break;
            
        case SysState::PAUSED:
            if(cmd_state == SysState::IDLE){
                requestAllDevices(SysState::IDLE);
                state_ = SysState::IDLE;
                std::cout << "[AVATAR-INFO]: Switch pause -> idle." << std::endl;
            }
            else if(cmd_state == SysState::ENGAGED && allInState(SysState::PAUSED)){
                requestAllDevices(SysState::ENGAGED);
                state_ = SysState::ENGAGED;
                std::cout << "[AVATAR-INFO]: Switch pause -> engage." << std::endl;
            }
            break;

        default:
            break;
    }

    if (state_before == SysState::ENGAGED && state_.load() != SysState::ENGAGED) {
        for (ArmControl* arm : arm_instances) {
            // UNSET = authority not in use this session, leave it
            if (arm->getAuthority() != CommandAuthority::UNSET)
                arm->setAuthority(CommandAuthority::HOLD, "left_engaged");
        }
    }
}

bool Avatar::allInState(SysState state) {
    for (auto& arm  : arm_instances) {
        auto it = device_records_.find(arm->getDeviceName());
        if (it != device_records_.end() && !it->second.active) continue;
        if (arm->getState() != state) return false;
    }
    for (auto& head : head_instances) {
        auto it = device_records_.find(head->getDeviceName());
        if (it != device_records_.end() && !it->second.active) continue;
        if (head->getState() != state) return false;
    }
    return true;
}

bool Avatar::anyoneInState(SysState state) {
    for (auto& arm  : arm_instances) {
        auto it = device_records_.find(arm->getDeviceName());
        if (it != device_records_.end() && !it->second.active) continue;
        if (arm->getState() == state) return true;
    }
    for (auto& head : head_instances) {
        auto it = device_records_.find(head->getDeviceName());
        if (it != device_records_.end() && !it->second.active) continue;
        if (head->getState() == state) return true;
    }
    return false;
}

void Avatar::requestAllDevices(SysState state) {
    for (auto& arm  : arm_instances) {
        auto it = device_records_.find(arm->getDeviceName());
        if (it != device_records_.end() && !it->second.active) continue;
        arm->requestState(state);
    }
    for (auto& head : head_instances) {
        auto it = device_records_.find(head->getDeviceName());
        if (it != device_records_.end() && !it->second.active) continue;
        head->requestState(state);
    }
}

#ifndef WITH_FRANKA
void Avatar::writeCameraParams() {
    std::string out_path = log_base_dir_ + "/camera_params.json";
    std::ofstream f(out_path);
    if (!f) {
        std::cerr << "[AVATAR] writeCameraParams: cannot open " << out_path << "\n";
        return;
    }

    auto q = [](const std::string& s) { return "\"" + s + "\""; };
    auto fmtd = [](double v) {
        char buf[32]; std::snprintf(buf, sizeof(buf), "%.8g", v); return std::string(buf);
    };

    f << "{\n";
    bool first_cam = true;
    for (const auto& sc : sim_->stream_cameras_) {
        const std::string& name = sc.camera_name;
        try {
            CameraIntrinsics intr = sim_->getCameraIntrinsics(name);
            CameraExtrinsics extr = sim_->getCameraExtrinsics(name);
            Eigen::Isometry3d T   = extr.asIsometry();

            if (!first_cam) f << ",\n";
            first_cam = false;

            f << "  " << q(name) << ": {\n";
            f << "    \"fx\": "     << fmtd(intr.fx)     << ",\n";
            f << "    \"fy\": "     << fmtd(intr.fy)     << ",\n";
            f << "    \"cx\": "     << fmtd(intr.cx)     << ",\n";
            f << "    \"cy\": "     << fmtd(intr.cy)     << ",\n";
            f << "    \"width\": "  << intr.width        << ",\n";
            f << "    \"height\": " << intr.height       << ",\n";
            f << "    \"T_world_cam\": [\n";
            for (int r = 0; r < 4; ++r) {
                f << "      [";
                for (int c = 0; c < 4; ++c) {
                    f << fmtd(T.matrix()(r, c));
                    if (c < 3) f << ", ";
                }
                f << "]";
                if (r < 3) f << ",";
                f << "\n";
            }
            f << "    ]\n";
            f << "  }";
        } catch (const std::exception& e) {
            std::cerr << "[AVATAR] writeCameraParams: " << name << ": " << e.what() << "\n";
        }
    }
    f << "\n}\n";
    std::cout << "[AVATAR] wrote " << out_path << "\n";
}
#endif
