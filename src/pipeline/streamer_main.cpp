#include <atomic>
#include <csignal>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include <gst/gst.h>
#include <yaml-cpp/yaml.h>

// must come before anything that pulls in windows.h
#include "network/platform_socket.hpp"

#include "pipeline/audio_streamer.hpp"
#include "pipeline/camera_channel.hpp"
#include "pipeline/episode_controller.hpp"
#include "twin/role.hpp"
#include "twin/config_overlay.hpp"

static std::vector<std::unique_ptr<CameraChannel>> g_channels;
static std::unique_ptr<EpisodeController>           g_episode_ctrl;
static std::unique_ptr<AudioStreamer>               g_audio;
static std::atomic<bool>                            g_running{true};

static void onSignal(int) { g_running = false; }

static StreamerConfig parseStreamConfig(const YAML::Node& n, int default_fps) {
    StreamerConfig c;
    c.host               = n["host"].as<std::string>();
    c.port               = n["port"].as<int>();
    c.feedback_port      = n["feedback_port"].as<int>(5005);
    c.status_port        = n["status_port"].as<int>(5007);
    c.status_interval_ms = n["status_interval_ms"].as<int>(500);
    c.fps                = n["fps"].as<int>(default_fps);
    c.bitrate_kbps       = n["bitrate_kbps"].as<int>(2000);
    c.fec_percentage     = n["fec_percentage"].as<int>(10);
    c.stream_width       = n["width"].as<int>(640);
    c.stream_height      = n["height"].as<int>(480);
    return c;
}

static LoggerConfig parseLogConfig(const YAML::Node& n) {
    LoggerConfig c;
    c.output_dir   = n["output_dir"].as<std::string>("logs");
    c.width        = n["width"].as<int>(224);
    c.height       = n["height"].as<int>(224);
    c.center_crop  = n["center_crop"].as<bool>(false);
    c.crop_x       = n["crop_x"].as<int>(0);
    c.crop_y       = n["crop_y"].as<int>(0);
    c.crop_w       = n["crop_w"].as<int>(0);
    c.crop_h       = n["crop_h"].as<int>(0);
    // camera_name is filled in by CameraChannel from its own name
    return c;
}

static AudioStreamerConfig parseAudioConfig(const YAML::Node& n) {
    AudioStreamerConfig c;
    c.enabled  = n["enabled"].as<bool>(false);
    c.device   = n["device"].as<std::string>("Maono");
    c.host     = n["host"].as<std::string>("");
    c.port     = n["port"].as<int>(5020);
    c.bitrate  = n["bitrate"].as<int>(64000);
    c.frame_ms = n["frame_ms"].as<int>(10);
    c.channels = n["channels"].as<int>(1);
    c.retry_s  = n["retry_s"].as<int>(5);
    return c;
}

static CameraChannelConfig parseCameraConfig(const YAML::Node& n) {
    CameraChannelConfig c;
    c.name             = n["name"].as<std::string>();
    c.source_type      = n["source_type"].as<std::string>("mujoco");
    c.shm_name         = n["shm_name"].as<std::string>("");
    c.realsense_serial = n["realsense_serial"].as<std::string>("");
    c.v4l2_device      = n["v4l2_device"].as<std::string>("/dev/video0");
    c.v4l2_format      = n["v4l2_format"].as<std::string>("yuyv");
    c.zed_serial       = n["zed_serial"].as<int>(0);
    c.zed_resolution   = n["zed_resolution"].as<std::string>("HD720");
    c.fps              = n["fps"].as<int>(30);
    c.source_width     = n["source_width"].as<int>(640);
    c.source_height    = n["source_height"].as<int>(480);
    c.exposure_100us   = n["exposure"] ? n["exposure"].as<int>() : n["exposure_100us"].as<int>(0);
    c.auto_exposure    = n["auto_exposure"] ? n["auto_exposure"].as<bool>() : (c.exposure_100us <= 0);
    c.gain             = n["gain"].as<int>(-1);
    c.undistort_file     = n["undistort"].as<std::string>("");
    c.raw_shm            = n["raw_shm"].as<std::string>("");
    c.stereo_combined    = n["stereo_combined"].as<bool>(false);
    c.stereo_partner_shm = n["stereo_partner_shm"].as<std::string>("");

    if (n["stream"]) {
        c.stream_enabled = n["stream"]["enabled"].as<bool>(false);
        if (c.stream_enabled) {
            c.stream = parseStreamConfig(n["stream"], c.fps);
            c.stream.source_width  = c.source_width;
            c.stream.source_height = c.source_height;
        }
    }

    if (n["log"]) {
        c.log_enabled = n["log"]["enabled"].as<bool>(false);
        if (c.log_enabled)
            c.log = parseLogConfig(n["log"]);
    }

    return c;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "[ERROR] WSAStartup failed" << std::endl;
        return 1;
    }
#endif

    // --avatar/--twin pick the role, any other arg overrides the config path
    std::string global_config_path = "../config/config.yaml";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg != "--twin" && arg != "--avatar") global_config_path = arg;
    }

    YAML::Node global_cfg;
    try {
        global_cfg = YAML::LoadFile(global_config_path);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to load global config: " << e.what() << std::endl;
    #ifdef _WIN32
            WSACleanup();
    #endif
        return 1;
    }

    ResolvedConfig resolved;
    try {
        resolved = resolveRoleConfig(global_cfg, parseRoleFlag(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << std::endl;
    #ifdef _WIN32
            WSACleanup();
    #endif
        return 1;
    }
    std::cout << "[INFO] Role: " << roleToString(resolved.role) << std::endl;

    std::string config_path;
    try {
        config_path = resolved.node["streamer_config"].as<std::string>();
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] config.yaml: " << roleToString(resolved.role)
                   << "_config missing/invalid 'streamer_config' key: " << e.what() << std::endl;
    #ifdef _WIN32
            WSACleanup();
    #endif
        return 1;
    }

    YAML::Node cfg;
    try {
        cfg = YAML::LoadFile(config_path);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to load streamer config: " << e.what() << std::endl;
    #ifdef _WIN32
            WSACleanup();
    #endif
        return 1;
    }

    // twin overlay avoids shm/port collisions when avatar and twin run on one machine
    if (resolved.role == Role::Twin && resolved.node["streamer_overlay"]) {
        try {
            applyTwinStreamerOverlay(cfg, resolved.node["streamer_overlay"].as<std::string>());
            std::cout << "[INFO] Applied twin streamer overlay: "
                      << resolved.node["streamer_overlay"].as<std::string>() << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[ERROR] " << e.what() << std::endl;
        #ifdef _WIN32
                WSACleanup();
        #endif
            return 1;
        }
    }

    gst_init(nullptr, nullptr);

    bool stereo = cfg["stereo"].as<bool>(false);
    std::cout << "[INFO] Stereo mode: " << (stereo ? "enabled" : "disabled") << std::endl;

    if (!cfg["cameras"] || !cfg["cameras"].IsSequence()) {
        std::cerr << "[ERROR] 'cameras' sequence missing from config" << std::endl;
        return 1;
    }

    try {
        for (const auto& cam_node : cfg["cameras"]) {
            std::string eye = cam_node["eye"].as<std::string>("mono");
            // "stereo" = combined side-by-side stream, "left"/"right" = two separate streams
            bool active = (eye == "aux") ||
                          (stereo ? (eye == "stereo" || eye == "left" || eye == "right")
                                  : (eye == "mono"));
            if (!cam_node["enabled"].as<bool>(true)) {
                std::cout << "[INFO] Skipping camera (enabled=false): "
                          << cam_node["name"].as<std::string>("?") << std::endl;
                continue;
            }
            if (!active) {
                std::cout << "[INFO] Skipping camera (eye=" << eye
                          << ", stereo=" << stereo << "): "
                          << cam_node["name"].as<std::string>("?") << std::endl;
                continue;
            }

            auto cam_cfg = parseCameraConfig(cam_node);
            std::cout << "[INFO] Registering camera: " << cam_cfg.name
                      << "  eye=" << eye
                      << "  source=" << cam_cfg.source_type
                      << "  stream=" << cam_cfg.stream_enabled
                      << "  log="    << cam_cfg.log_enabled << std::endl;
            g_channels.push_back(std::make_unique<CameraChannel>(cam_cfg));
        }
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Camera init: " << e.what() << std::endl;
        return 1;
    }

    int ep_port = cfg["episode_listener_port"].as<int>(7000);
    g_episode_ctrl = std::make_unique<EpisodeController>(ep_port);

    g_episode_ctrl->onEpisodeStart([](const std::string& sess, int idx,
                                       const std::string& log_dir) {
        for (auto& ch : g_channels) ch->onEpisodeStart(sess, idx, log_dir);
    });
    g_episode_ctrl->onEpisodeEnd([](const std::string& sess, int idx,
                                    const std::string& reason) {
        for (auto& ch : g_channels) ch->onEpisodeEnd(sess, idx, reason);
    });

    std::signal(SIGINT,  onSignal);
    std::signal(SIGTERM, onSignal);

    try {
        g_episode_ctrl->start();
        for (auto& ch : g_channels) ch->start();

        if (cfg["audio"]) {
            AudioStreamerConfig acfg = parseAudioConfig(cfg["audio"]);
            if (acfg.enabled && acfg.host.empty()) {
                std::cerr << "[Audio] 'audio.host' missing, audio disabled" << std::endl;
            } else if (acfg.enabled) {
                g_audio = std::make_unique<AudioStreamer>(acfg);
                g_audio->start();
            } else {
                std::cout << "[Audio] disabled in config" << std::endl;
            }
        } else {
            std::cout << "[Audio] no 'audio' block in config, audio off" << std::endl;
        }

        std::cout << "[INFO] Pipeline running with " << g_channels.size()
                  << " camera(s). Ctrl+C to stop." << std::endl;

        while (g_running)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));

    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << std::endl;
    }

    std::cout << "[INFO] Shutting down..." << std::endl;
    if (g_audio) { g_audio->stop(); g_audio.reset(); }
    for (auto& ch : g_channels) ch->stop();
    g_episode_ctrl->stop();
    g_channels.clear();

    gst_deinit();
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
