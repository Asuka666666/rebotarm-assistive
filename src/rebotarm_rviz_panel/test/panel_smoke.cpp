#include <QApplication>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QKeyEvent>
#include <QWheelEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QTimer>
#include <pluginlib/class_loader.hpp>
#include <rviz_common/config.hpp>
#include <rviz_common/panel.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/srv/set_parameters.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <rebotarm_msgs/msg/arm_status.hpp>
#include <iostream>

int main(int argc, char **argv) {
  QApplication app(argc, argv);
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("panel_smoke_backend");
  const auto prefix = std::string("/") + qEnvironmentVariable("REBOTARM_SAFETY_NAMESPACE", "rebotarm").toStdString();
  int homes = 0, stops = 0, releases = 0;
  auto home = node->create_service<std_srvs::srv::Trigger>(prefix + "/stop_and_home",
    [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) { ++homes; response->success = true; response->message = "home accepted"; });
  auto stop = node->create_service<std_srvs::srv::Trigger>(prefix + "/safety_stop",
    [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) { ++stops; response->success = true; response->message = "stop accepted"; });
  auto release = node->create_service<std_srvs::srv::Trigger>(prefix + "/safety_release",
    [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) { ++releases; response->success = true; response->message = "release accepted"; });
  auto publisher = node->create_publisher<rebotarm_msgs::msg::ArmStatus>(prefix + "/arm_status", rclcpp::QoS(1).transient_local());
  pluginlib::ClassLoader<rviz_common::Panel> loader("rviz_common", "rviz_common::Panel");
  auto panel = loader.createSharedInstance("rebotarm_rviz_panel/SafetyPanel");
  panel->resize(360, 500);
  panel->show();
  if (qEnvironmentVariableIsSet("REBOTARM_TEST_CUP_PANEL")) {
    rviz_common::Config config;
    config.mapSetValue("Stop Only", "true");
    config.mapSetValue("Arm Namespace", "cup_transfer");
    panel->load(config);
    auto cup_status = node->create_publisher<rebotarm_msgs::msg::ArmStatus>(
      "/cup_transfer/arm_status", rclcpp::QoS(1).transient_local());
    auto cup_json_status = node->create_publisher<std_msgs::msg::String>(
      "/cup_transfer/status", rclcpp::QoS(1).transient_local());
    auto cup_mode_state = node->create_publisher<std_msgs::msg::String>(
      "/cup_transfer/mode_state", rclcpp::QoS(1).transient_local());
    auto cup_llm_state = node->create_publisher<std_msgs::msg::String>(
      "/cup_transfer/llm/state", rclcpp::QoS(1).transient_local());
    auto cup_voice_state = node->create_publisher<std_msgs::msg::String>(
      "/cup_transfer/voice/state", rclcpp::QoS(1).transient_local());
    std::string received_llm_prompt;
    bool llm_cancel_received = false;
    bool llm_voice_received = false;
    auto cup_llm_prompt_sub = node->create_subscription<std_msgs::msg::String>(
      "/cup_transfer/llm/prompt", 10,
      [&](std_msgs::msg::String::ConstSharedPtr msg) { received_llm_prompt = msg->data; });
    auto cup_llm_voice = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/voice/listen_llm",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        llm_voice_received = true;
        response->success = true;
        response->message = "listening";
      });
    auto cup_llm_cancel = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/llm/cancel",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        llm_cancel_received = true;
        response->success = true;
        response->message = "canceled";
      });
    bool home_received = false;
    bool pour_ab_received = false, pour_ba_received = false;
    bool scan_serve_received = false, scan_stop_received = false, scan_release_received = false;
    bool scan_entered_group_ok = false, scan_back_to_groups_ok = false, scan_move_fwd_received = false;
    double last_pitch_param = -1.0, last_pour_tilt_param = -1.0, last_pour_radial_param = 999.0;
    int enable_requests = 0, disable_requests = 0;
    auto cup_params = node->create_service<rcl_interfaces::srv::SetParameters>(
      "/cup_transfer/physics/set_parameters",
      [&](rcl_interfaces::srv::SetParameters::Request::SharedPtr req,
          rcl_interfaces::srv::SetParameters::Response::SharedPtr resp) {
        for (const auto &p : req->parameters) {
          if (p.name == "grasp_pitch_deg") last_pitch_param = p.value.double_value;
          if (p.name == "pour_tilt_deg") last_pour_tilt_param = p.value.double_value;
          if (p.name == "pour_radial_offset_m") last_pour_radial_param = p.value.double_value;
          rcl_interfaces::msg::SetParametersResult r;
          r.successful = true;
          resp->results.push_back(r);
        }
      });
    auto cup_home = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/home",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        home_received = true;
        response->success = true;
      });
    auto cup_pour_ab = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/pour_ab",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        pour_ab_received = true;
        response->success = true;
      });
    auto cup_pour_ba = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/pour_ba",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        pour_ba_received = true;
        response->success = true;
      });
    auto cup_serve = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/serve_to_mouth",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        scan_serve_received = true;
        response->success = true;
      });
    auto cup_move_fwd = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/move_forward",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        scan_move_fwd_received = true;
        response->success = true;
      });
    auto cup_stop = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/safety_stop",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        scan_stop_received = true;
        response->success = true;
      });
    auto cup_release = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/safety_release",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        scan_release_received = true;
        response->success = true;
      });
    auto cup_enable = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/enable",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        ++enable_requests;
        response->success = true;
      });
    auto cup_disable = node->create_service<std_srvs::srv::Trigger>("/cup_transfer/disable",
      [&](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        ++disable_requests;
        response->success = true;
      });
    QPushButton *return_button = nullptr, *enable_button = nullptr, *disable_button = nullptr;
    QPushButton *vision_gesture_button = nullptr, *vision_face_button = nullptr, *scan_button = nullptr;
    QPushButton *scan_faster_button = nullptr, *pour_ab_button = nullptr, *pour_ba_button = nullptr;
    QPushButton *llm_send_button = nullptr, *llm_voice_button = nullptr, *llm_cancel_button = nullptr;
    for (auto *button : panel->findChildren<QPushButton *>()) {
      if (button->text() == QString::fromUtf8("归位")) return_button = button;
      if (button->text() == QString::fromUtf8("电机使能")) enable_button = button;
      if (button->text() == QString::fromUtf8("电机失能")) disable_button = button;
      if (button->text() == QString::fromUtf8("开启手势控制")) vision_gesture_button = button;
      if (button->text() == QString::fromUtf8("开启面部控制")) vision_face_button = button;
      if (button->text() == QString::fromUtf8("开启单开关扫描")) scan_button = button;
      if (button->text() == QString::fromUtf8("快")) scan_faster_button = button;
      if (button->text() == QString::fromUtf8("A → B 倒水")) pour_ab_button = button;
      if (button->text() == QString::fromUtf8("B → A 倒水")) pour_ba_button = button;
      if (button->text() == QString::fromUtf8("发送")) llm_send_button = button;
      if (button->text() == QString::fromUtf8("🎤 语音")) llm_voice_button = button;
      if (button->text() == QString::fromUtf8("中止执行")) llm_cancel_button = button;
    }
    QLineEdit *llm_input = nullptr;
    for (auto *edit : panel->findChildren<QLineEdit *>()) {
      if (edit->placeholderText().contains(QString::fromUtf8("自然语言"))) llm_input = edit;
    }
    if (!return_button || !return_button->isVisible() || return_button->isEnabled() ||
      !enable_button || enable_button->isVisible() || !disable_button || disable_button->isVisible() ||
      !vision_gesture_button || !vision_face_button || !scan_button || !scan_button->isVisible() ||
      !scan_faster_button || !pour_ab_button || !pour_ab_button->isVisible() ||
      !pour_ba_button || !pour_ba_button->isVisible() ||
      !llm_input || !llm_send_button || !llm_voice_button || !llm_cancel_button) return 2;
    QComboBox *pitch_mode = nullptr;
    for (auto *combo : panel->findChildren<QComboBox *>()) {
      if (combo->count() >= 2 && combo->itemData(0).toString() == "auto") {
        pitch_mode = combo;
        break;
      }
    }
    QDoubleSpinBox *pitch_spin = nullptr, *grasp_z_spin = nullptr;
    for (auto *sp : panel->findChildren<QDoubleSpinBox *>()) {
      if (sp->suffix() == QString::fromUtf8("°")) {
        pitch_spin = sp;
      } else if (sp->suffix() == QString::fromUtf8(" mm") && sp->minimum() == -50.0 && !grasp_z_spin) {
        grasp_z_spin = sp;
      }
    }
    if (!pitch_mode || !pitch_mode->isVisible() || !pitch_spin || !grasp_z_spin) return 2;
    {
      const double before = grasp_z_spin->value();
      QWheelEvent wheel(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, 120),
                        Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase, false);
      QApplication::sendEvent(grasp_z_spin, &wheel);
      if (wheel.isAccepted() || grasp_z_spin->value() != before) return 4;
    }
    auto cam_panel = loader.createSharedInstance("rebotarm_rviz_panel/CameraPanel");
    if (!cam_panel) return 3;
    cam_panel->resize(360, 600);
    cam_panel->show();
    cam_panel.reset();
    std_msgs::msg::String status_json;
    status_json.data = R"({"session_id":"sim-1","hardware_mode":true,"grasp_pitch_mode":"auto","grasp_pitch_deg":0.0,"recommended_pitch_deg":55.0,"recommended_strategy":"斜上抓取","recommended_reason":"距底座 20 cm，25° 不可达，推荐 55° 斜上抓取","grasp_z_offset_m":0.045,"place_z_offset_m":0.053,"pour_tilt_deg":95.0,"pour_radial_offset_m":-0.018,"cup_pair":{"locked":false,"ready":true,"four_tag_ready":true,"marker_count":4,"spread_mm":0.8,"A_xy_m":[0.393,-0.064],"B_xy_m":[0.378,0.125]}})";
    cup_json_status->publish(status_json);
    int ticks = 0;
    int phase = 0;
    int phase_tick = 0;
    bool mode_resync_ok = false;
    auto has_visible_label = [&](const QString &needle) {
      for (auto *lbl : panel->findChildren<QLabel *>()) {
        if (lbl->isVisible() && lbl->text().contains(needle)) return true;
      }
      return false;
    };
    auto confirm_disable = [&](QMessageBox::StandardButton choice) {
      QTimer::singleShot(0, [&panel, choice]() {
        if (auto *dialog = panel->findChild<QMessageBox *>()) dialog->button(choice)->click();
      });
      disable_button->click();
    };
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, [&]() {
      rclcpp::spin_some(node);
      rebotarm_msgs::msg::ArmStatus status;
      status.mode = "hardware";
      if (phase == 0 || phase == 6) {
        status.state_machine = "RUNNING";
      } else if (phase == 7) {
        status.state_machine = "SAFETY_STOPPED";
      } else {
        status.state_machine = "IDLE";
      }
      status.enabled = status.control_loop_active = enable_requests > disable_requests;
      cup_status->publish(status);
      auto press_space = [&]() {
        QKeyEvent ev(QEvent::KeyPress, Qt::Key_Space, Qt::NoModifier, " ");
        QApplication::sendEvent(panel.get(), &ev);
      };
      if (phase == 0 && enable_button->isVisible()) {
        if (enable_button->isEnabled() || disable_button->isEnabled()) { app.quit(); return; }
        phase = 1;
      }
      if (phase == 1 && enable_button->isEnabled() && !disable_button->isEnabled() && !return_button->isEnabled()) {
        phase = 2;
        enable_button->click();
      }
      if (phase == 2 && disable_button->isEnabled() && !enable_button->isEnabled() && return_button->isEnabled()) {
        timer.stop();
        confirm_disable(QMessageBox::Cancel);
        confirm_disable(QMessageBox::Yes);
        phase = 3;
        timer.start();
      }
      if (phase == 3 && enable_button->isEnabled() && !return_button->isEnabled()) {
        phase = 4;
        enable_button->click();
      }
      if (phase == 4 && return_button->isEnabled() && pour_ab_button->isEnabled() &&
          has_visible_label(QString::fromUtf8("双杯就绪（4 标记"))) {
        pitch_mode->setCurrentIndex(1);
        pitch_spin->setValue(60.0);
        pour_ab_button->click();
        phase = 41;
      } else if (phase == 41 && pour_ab_received && pour_ba_button->isEnabled()) {
        pour_ba_button->click();
        phase = 42;
      } else if (phase == 42 && pour_ba_received && return_button->isEnabled()) {
        phase = 5;
        return_button->click();
      }
      if (phase == 5 && home_received && last_pitch_param == 60.0 && return_button->isEnabled()) {
        scan_button->click();
        press_space();  // Level 1 -> enter Module 0 (送杯到嘴边), must NOT trigger serve yet
        if (!scan_serve_received && has_visible_label(QString::fromUtf8("返回模块选择"))) {
          scan_entered_group_ok = true;
        }
        phase = 51;
        phase_tick = ticks;
      } else if (phase == 51 && ticks - phase_tick >= 16) {
        press_space();  // Level 2 item 0 -> serve_to_mouth (after >400ms debounce, <1200ms step)
        phase = 6;
      }
      if (phase == 6 && scan_serve_received && !return_button->isEnabled()) {
        press_space();  // Running -> immediate safety_stop
        phase = 7;
      }
      if (phase == 7 && scan_stop_received) {
        if (ticks % 16 == 0) press_space();  // Locked -> safety_release (respects 400ms debounce)
      }
      if (phase == 7 && scan_release_received) {
        phase = 71;
        phase_tick = ticks;
      } else if (phase == 71 && return_button->isEnabled() && ticks - phase_tick >= 16) {
        // Speed up scan to 600ms, enter Module 0, then wait for "▶ ↩ 返回模块选择" to back out to Module 1 (水杯移动).
        scan_faster_button->click();
        scan_faster_button->click();
        press_space();  // Level 1 -> enter Module 0 (送杯到嘴边)
        phase = 72;
        phase_tick = ticks;
      } else if (phase == 72 && ticks - phase_tick >= 16 &&
                 has_visible_label(QString::fromUtf8("▶ ↩ 返回模块选择"))) {
        press_space();  // Back out to Level 1 -> advances to Module 1 (水杯移动)
        if (has_visible_label(QString::fromUtf8("▶ 🧭 水杯移动"))) {
          scan_back_to_groups_ok = true;
        }
        phase = 73;
        phase_tick = ticks;
      } else if (phase == 73 && ticks - phase_tick >= 16) {
        // Restore 1.2s interval so we have plenty of time to trigger item 0 inside 水杯移动.
        press_space();  // Enter Module 1 (水杯移动)
        phase = 74;
        phase_tick = ticks;
      } else if (phase == 74 && ticks - phase_tick >= 15 &&
                 has_visible_label(QString::fromUtf8("▶ ↑ 向前（推远）"))) {
        press_space();  // Trigger move_forward inside 水杯移动
        phase = 75;
      } else if (phase == 75 && scan_move_fwd_received) {
        scan_button->click();
        std_msgs::msg::String switching_msg;
        switching_msg.data = R"({"switching":true,"target":"real","vision_mode":"overhead","message":"正在当前窗口切换至单相机模式…"})";
        cup_mode_state->publish(switching_msg);
        phase = 8;
      } else if (phase == 8 && !return_button->isEnabled()) {
        std_msgs::msg::String done_msg;
        done_msg.data = R"({"switching":false,"target":"real","vision_mode":"overhead","message":""})";
        cup_mode_state->publish(done_msg);
        std_msgs::msg::String next_session_json;
        next_session_json.data = R"({"session_id":"hw-2","hardware_mode":true,"ibvs_enabled":false,"grasp_pitch_mode":"auto","grasp_pitch_deg":0.0,"recommended_pitch_deg":25.0,"recommended_strategy":"水平侧推","recommended_reason":"距底座 32 cm，推荐 25° 水平侧推","grasp_z_offset_m":0.012,"place_z_offset_m":0.015})";
        cup_json_status->publish(next_session_json);
        phase = 9;
      } else if (phase == 9 && return_button->isEnabled() && std::abs(grasp_z_spin->value() - 12.0) < 0.2) {
        mode_resync_ok = true;
        std_msgs::msg::String llm_ready_msg;
        llm_ready_msg.data = R"({"ready":true,"busy":false,"model":"qwen3:8b","status_message":"Ollama (qwen3:8b) 已预热进显存","pending_actions":[],"last_execution":[]})";
        cup_llm_state->publish(llm_ready_msg);
        std_msgs::msg::String voice_ready_msg;
        voice_ready_msg.data = R"({"model_ready":true,"continuous":false,"route_to_llm":true,"llm_listening":false,"mode":"idle","last_result":"ready"})";
        cup_voice_state->publish(voice_ready_msg);
        phase = 10;
      } else if (phase == 10 && llm_input->isVisible() && llm_input->isEnabled() && llm_voice_button->isEnabled()) {
        llm_voice_button->click();
        llm_input->setText(QString::fromUtf8("把杯子举到半空中"));
        phase = 11;
      } else if (phase == 11 && llm_voice_received && llm_send_button->isEnabled()) {
        llm_send_button->click();
        phase = 12;
      } else if (phase == 12 && received_llm_prompt.find("把杯子举到半空中") != std::string::npos &&
                 received_llm_prompt.find("\"auto_confirm\":true") != std::string::npos) {
        std_msgs::msg::String llm_busy_msg;
        llm_busy_msg.data = R"({"ready":true,"busy":true,"model":"qwen3:8b","status_message":"正在执行 1 步原子动作…","pending_actions":[],"last_execution":[]})";
        cup_llm_state->publish(llm_busy_msg);
        phase = 13;
      } else if (phase == 13 && llm_cancel_button->isVisible() && llm_cancel_button->isEnabled()) {
        llm_cancel_button->click();
        phase = 14;
      } else if (phase == 14 && llm_cancel_received) {
        app.quit();
      }
      if (++ticks > 500) app.quit();
    });
    timer.start(30);
    app.exec();
    panel.reset();
    rclcpp::shutdown();
    return home_received && pour_ab_received && pour_ba_received &&
      std::abs(last_pour_tilt_param - 95.0) < 0.1 && std::abs(last_pour_radial_param + 0.018) < 1e-4 &&
      enable_requests == 2 && disable_requests == 1 && last_pitch_param == 60.0 &&
      scan_entered_group_ok && scan_serve_received && scan_stop_received && scan_release_received &&
      scan_back_to_groups_ok && scan_move_fwd_received && mode_resync_ok &&
      received_llm_prompt.find("把杯子举到半空中") != std::string::npos && llm_voice_received && llm_cancel_received ? 0 : 1;
  }
  QPushButton *home_button = nullptr, *stop_button = nullptr, *release_button = nullptr;
  for (auto button : panel->findChildren<QPushButton *>()) {
    if (button->text().contains(QString::fromUtf8("停止并"))) home_button = button;
    else if (button->text().contains(QString::fromUtf8("解除锁止"))) release_button = button;
    else if (button->text().contains(QString::fromUtf8("急停"))) stop_button = button;
  }
  if (!home_button || !stop_button || !release_button || release_button->isEnabled()) return 2;
  int ticks = 0;
  int phase = 0;
  bool success = false;
  QTimer timer;
  QObject::connect(&timer, &QTimer::timeout, [&]() {
    rclcpp::spin_some(node);
    rebotarm_msgs::msg::ArmStatus status;
    status.state_machine = releases ? "IDLE" : (stops ? "SAFETY_STOPPED" : "SAFETY_HOMING");
    status.enabled = true;
    status.control_loop_active = true;
    publisher->publish(status);
    if (phase == 0 && home_button->isEnabled()) {
      if (release_button->isEnabled()) { app.quit(); return; }
      home_button->click(); phase = 1;
    }
    if (phase == 1 && homes == 1 && stop_button->isEnabled()) { stop_button->click(); phase = 2; }
    if (phase == 2 && stops == 1) {
      for (auto label : panel->findChildren<QLabel *>()) {
        if (label->text().contains("stop accepted")) phase = 3;
      }
    }
    if (phase == 3) {
      for (auto label : panel->findChildren<QLabel *>()) {
        if (label->text().contains("SAFETY_STOPPED") && release_button->isEnabled()) {
          panel->grab().save("/tmp/rebotarm_rviz_safety_panel.png");
          release_button->click(); phase = 4;
        }
      }
    }
    if (phase == 4 && releases == 1) {
      for (auto label : panel->findChildren<QLabel *>()) {
        if (label->text().contains("release accepted")) phase = 5;
      }
    }
    if (phase == 5) {
      for (auto label : panel->findChildren<QLabel *>()) {
        if (label->text().contains("IDLE") && !release_button->isEnabled()) {
          success = true; app.quit();
        }
      }
    }
    if (++ticks > 300) app.quit();
  });
  timer.start(30);
  app.exec();
  panel.reset();
  rclcpp::shutdown();
  std::cout << "home requests=" << homes << " stop requests=" << stops << " releases=" << releases << " success=" << success << '\n';
  return success ? 0 : 1;
}
