#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <vector>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QTimer>
#include <QVBoxLayout>
#include <rviz_common/panel.hpp>
#include <rviz_common/config.hpp>
#include <rviz_common/display.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/display_group.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/srv/set_parameters.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <rebotarm_msgs/msg/arm_status.hpp>

namespace rebotarm_rviz_panel {
class NoWheelFilter : public QObject {
public:
  using QObject::QObject;
protected:
  bool eventFilter(QObject *, QEvent *event) override {
    if (event->type() == QEvent::Wheel) {
      event->ignore();
      return true;
    }
    return false;
  }
};

class SafetyPanel : public rviz_common::Panel {
public:
  explicit SafetyPanel(QWidget *parent = nullptr) : Panel(parent) {
    auto *outer_layout = new QVBoxLayout(this);
    outer_layout->setContentsMargins(0, 0, 0, 0);
    outer_layout->setSpacing(4);
    error_box_ = new QLabel(this);
    error_box_->setWordWrap(true);
    error_box_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    error_box_->setStyleSheet(
      "background:#ffebee;color:#b71c1c;border:1px solid #c62828;"
      "border-radius:4px;padding:6px;margin:4px 6px 0 6px;font-weight:bold;");
    error_box_->hide();
    outer_layout->addWidget(error_box_);
    auto *scroll = new QScrollArea(this);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidgetResizable(true);
    auto *content = new QWidget(scroll);
    scroll->setWidget(content);
    outer_layout->addWidget(scroll);
    auto *layout = new QVBoxLayout(content);
    layout->setContentsMargins(6, 6, 6, 6);
    layout->setSpacing(5);
    title_ = new QLabel(QString::fromUtf8("机械臂停止与复位"));
    layout->addWidget(title_);
    namespace_ = new QLineEdit(qEnvironmentVariable("REBOTARM_SAFETY_NAMESPACE", "rebotarm"));
    namespace_label_ = new QLabel(QString::fromUtf8("机械臂命名空间"));
    layout->addWidget(namespace_label_);
    layout->addWidget(namespace_);
    stop_ = new QPushButton(QString::fromUtf8("软件急停 / 中断复位"));
    stop_->setMinimumHeight(52);
    stop_->setStyleSheet(colored_btn_style("#b71c1c", "font-size:18px;"));
    home_ = new QPushButton(QString::fromUtf8("停止并缓慢复位"));
    home_->setMinimumHeight(48);
    run_ = new QPushButton(QString::fromUtf8("一键夹杯到托盘"));
    run_->hide();
    return_ = new QPushButton(QString::fromUtf8("归位"));
    return_->setEnabled(false);
    return_->hide();
    release_ = new QPushButton(QString::fromUtf8("解除锁止 / 恢复控制"));
    release_->setMinimumHeight(44);
    release_->setEnabled(false);
    power_controls_ = new QWidget(this);
    auto *power_layout = new QHBoxLayout(power_controls_);
    power_layout->setContentsMargins(0, 0, 0, 0);
    enable_ = new QPushButton(QString::fromUtf8("电机使能"));
    disable_ = new QPushButton(QString::fromUtf8("电机失能"));
    enable_->setEnabled(false);
    disable_->setEnabled(false);
    power_layout->addWidget(enable_);
    power_layout->addWidget(disable_);
    power_controls_->hide();

    mode_controls_ = new QGroupBox(QString::fromUtf8("运行模式与真机相机"), this);
    auto *mode_outer = new QVBoxLayout(mode_controls_);
    mode_outer->setContentsMargins(6, 4, 6, 4);
    mode_outer->setSpacing(4);
    hw_camera_mode_ = new QComboBox(mode_controls_);
    hw_camera_mode_->setMinimumHeight(26);
    hw_camera_mode_->addItem(QString::fromUtf8("双相机（顶视 ArUco + 腕部 IBVS）"), "dual");
    hw_camera_mode_->addItem(QString::fromUtf8("单相机（纯顶视 ArUco）"), "overhead");
    mode_outer->addWidget(hw_camera_mode_);
    auto *mode_layout = new QHBoxLayout;
    mode_layout->setContentsMargins(0, 0, 0, 0);
    connect_hw_ = new QPushButton(QString::fromUtf8("连接真机"));
    connect_hw_->setMinimumHeight(32);
    connect_hw_->setStyleSheet(colored_btn_style("#2e7d32"));
    switch_sim_ = new QPushButton(QString::fromUtf8("切回仿真"));
    switch_sim_->setMinimumHeight(32);
    connect_hw_->setEnabled(false);
    switch_sim_->setEnabled(false);
    mode_layout->addWidget(connect_hw_);
    mode_layout->addWidget(switch_sim_);
    mode_outer->addLayout(mode_layout);
    mode_controls_->hide();

    grasp_box_ = new QGroupBox(QString::fromUtf8("抓取角度、位置与速度"), this);
    auto *grasp_layout = new QVBoxLayout(grasp_box_);
    grasp_layout->setContentsMargins(6, 4, 6, 4);
    grasp_layout->setSpacing(4);
    recommended_label_ = new QLabel(QString::fromUtf8("系统推荐：等待识别杯子和托盘"));
    recommended_label_->setWordWrap(true);
    recommended_label_->setStyleSheet("color:#1565c0;font-weight:bold;");
    grasp_layout->addWidget(recommended_label_);
    auto *grasp_form = new QFormLayout;
    grasp_form->setContentsMargins(0, 0, 0, 0);
    grasp_form->setVerticalSpacing(3);
    pitch_mode_ = new QComboBox(grasp_box_);
    pitch_mode_->setMinimumHeight(24);
    pitch_mode_->addItem(QString::fromUtf8("自动（使用推荐值）"), "auto");
    pitch_mode_->addItem(QString::fromUtf8("手动指定角度"), "manual");
    pitch_spin_ = new QDoubleSpinBox(grasp_box_);
    pitch_spin_->setMinimumHeight(24);
    pitch_spin_->setRange(20.0, 75.0);
    pitch_spin_->setSingleStep(5.0);
    pitch_spin_->setDecimals(0);
    pitch_spin_->setSuffix(QString::fromUtf8("°"));
    pitch_spin_->setValue(25.0);
    pitch_spin_->setEnabled(false);
    grasp_radial_spin_ = new QDoubleSpinBox(grasp_box_);
    grasp_radial_spin_->setMinimumHeight(24);
    grasp_radial_spin_->setRange(-35.0, 50.0);
    grasp_radial_spin_->setSingleStep(2.0);
    grasp_radial_spin_->setDecimals(1);
    grasp_radial_spin_->setSuffix(QString::fromUtf8(" mm"));
    grasp_radial_spin_->setToolTip(QString::fromUtf8("正值=沿杯子方向往前伸，负值=往底座回缩"));
    grasp_radial_spin_->setValue(0.0);
    grasp_z_spin_ = new QDoubleSpinBox(grasp_box_);
    grasp_z_spin_->setMinimumHeight(24);
    grasp_z_spin_->setRange(-50.0, 120.0);
    grasp_z_spin_->setSingleStep(1.0);
    grasp_z_spin_->setDecimals(1);
    grasp_z_spin_->setSuffix(QString::fromUtf8(" mm"));
    grasp_z_spin_->setValue(0.0);
    place_z_spin_ = new QDoubleSpinBox(grasp_box_);
    place_z_spin_->setMinimumHeight(24);
    place_z_spin_->setRange(-50.0, 120.0);
    place_z_spin_->setSingleStep(1.0);
    place_z_spin_->setDecimals(1);
    place_z_spin_->setSuffix(QString::fromUtf8(" mm"));
    place_z_spin_->setValue(0.0);
    grasp_close_spin_ = new QDoubleSpinBox(grasp_box_);
    grasp_close_spin_->setMinimumHeight(24);
    grasp_close_spin_->setRange(0.0, 25.0);
    grasp_close_spin_->setSingleStep(1.0);
    grasp_close_spin_->setDecimals(1);
    grasp_close_spin_->setSuffix(QString::fromUtf8(" mm"));
    grasp_close_spin_->setToolTip(QString::fromUtf8("夹杯时夹爪闭合余量（每侧指垫）：越大夹得越紧越拢，越小越轻柔防压扁软杯（真机默认 9.0 mm）"));
    grasp_close_spin_->setValue(9.0);
    speed_spin_ = new QDoubleSpinBox(grasp_box_);
    speed_spin_->setMinimumHeight(24);
    speed_spin_->setRange(50.0, 250.0);
    speed_spin_->setSingleStep(10.0);
    speed_spin_->setDecimals(0);
    speed_spin_->setSuffix(QString::fromUtf8("%"));
    speed_spin_->setToolTip(QString::fromUtf8("机械臂运动速度倍率：100% 为默认速度，50% 更慢更稳，250% 为 2.5 倍速"));
    speed_spin_->setValue(100.0);
    grasp_form->addRow(QString::fromUtf8("角度模式"), pitch_mode_);
    grasp_form->addRow(QString::fromUtf8("抓取俯仰角"), pitch_spin_);
    grasp_form->addRow(QString::fromUtf8("抓杯前后偏移"), grasp_radial_spin_);
    grasp_form->addRow(QString::fromUtf8("抓杯 Z 偏移"), grasp_z_spin_);
    grasp_form->addRow(QString::fromUtf8("放杯 Z 偏移"), place_z_spin_);
    grasp_form->addRow(QString::fromUtf8("夹爪闭合度"), grasp_close_spin_);
    grasp_form->addRow(QString::fromUtf8("运动速度"), speed_spin_);
    grasp_layout->addLayout(grasp_form);
    strategy_hint_ = new QLabel(QString::fromUtf8("策略：≤35° 水平侧推，>35° 斜上垂直下插"));
    strategy_hint_->setWordWrap(true);
    strategy_hint_->setStyleSheet("color:#555;font-size:11px;");
    grasp_layout->addWidget(strategy_hint_);
    grasp_box_->hide();

    scene_box_ = new QGroupBox(QString::fromUtf8("仿真杯子与托盘位置（可在 3D 直接拖拽）"), this);
    auto *scene_outer = new QVBoxLayout(scene_box_);
    scene_outer->setContentsMargins(6, 4, 6, 4);
    scene_outer->setSpacing(4);
    auto *scene_grid = new QGridLayout;
    scene_grid->setContentsMargins(0, 0, 0, 0);
    scene_grid->setHorizontalSpacing(4);
    scene_grid->setVerticalSpacing(3);
    auto make_xy_spin = [this](double lo, double hi, double val) {
      auto *sp = new QDoubleSpinBox(scene_box_);
      sp->setMinimumHeight(24);
      sp->setRange(lo, hi);
      sp->setSingleStep(1.0);
      sp->setDecimals(1);
      sp->setSuffix(QString::fromUtf8(" cm"));
      sp->setValue(val);
      return sp;
    };
    cup_x_spin_ = make_xy_spin(-4.5, 46.5, 32.0);
    cup_y_spin_ = make_xy_spin(-25.5, 25.5, -13.5);
    tray_x_spin_ = make_xy_spin(-1.0, 43.0, 35.0);
    tray_y_spin_ = make_xy_spin(-22.8, 22.8, 13.5);
    scene_grid->addWidget(new QLabel(QString::fromUtf8("杯子 X")), 0, 0);
    scene_grid->addWidget(cup_x_spin_, 0, 1);
    scene_grid->addWidget(new QLabel(QString::fromUtf8("Y")), 0, 2);
    scene_grid->addWidget(cup_y_spin_, 0, 3);
    scene_grid->addWidget(new QLabel(QString::fromUtf8("托盘 X")), 1, 0);
    scene_grid->addWidget(tray_x_spin_, 1, 1);
    scene_grid->addWidget(new QLabel(QString::fromUtf8("Y")), 1, 2);
    scene_grid->addWidget(tray_y_spin_, 1, 3);
    scene_outer->addLayout(scene_grid);
    auto *scene_btns = new QHBoxLayout;
    scene_btns->setContentsMargins(0, 0, 0, 0);
    reset_scene_ = new QPushButton(QString::fromUtf8("默认位置"));
    reset_scene_->setMinimumHeight(26);
    random_scene_ = new QPushButton(QString::fromUtf8("随机摆放"));
    random_scene_->setMinimumHeight(26);
    scene_btns->addWidget(reset_scene_);
    scene_btns->addWidget(random_scene_);
    scene_outer->addLayout(scene_btns);
    scene_box_->hide();

    move_box_ = new QGroupBox(QString::fromUtf8("水杯任意移动（面向机械臂视角）"), this);
    auto *move_outer = new QVBoxLayout(move_box_);
    move_outer->setContentsMargins(6, 4, 6, 4);
    move_outer->setSpacing(4);
    auto *step_row = new QHBoxLayout;
    step_row->setContentsMargins(0, 0, 0, 0);
    step_row->addWidget(new QLabel(QString::fromUtf8("单步距离")));
    move_step_spin_ = new QDoubleSpinBox(move_box_);
    move_step_spin_->setMinimumHeight(24);
    move_step_spin_->setRange(3.0, 20.0);
    move_step_spin_->setSingleStep(1.0);
    move_step_spin_->setDecimals(1);
    move_step_spin_->setSuffix(QString::fromUtf8(" cm"));
    move_step_spin_->setValue(8.0);
    step_row->addWidget(move_step_spin_);
    move_outer->addLayout(step_row);
    auto *dir_grid = new QGridLayout;
    dir_grid->setContentsMargins(0, 0, 0, 0);
    dir_grid->setSpacing(4);
    move_fwd_ = new QPushButton(QString::fromUtf8("↑ 向前（推远）"));
    move_bwd_ = new QPushButton(QString::fromUtf8("↓ 向后（拉近）"));
    move_left_ = new QPushButton(QString::fromUtf8("← 向左移"));
    move_right_ = new QPushButton(QString::fromUtf8("→ 向右移"));
    for (auto *btn : {move_fwd_, move_bwd_, move_left_, move_right_}) {
      btn->setMinimumHeight(28);
      btn->setEnabled(false);
    }
    dir_grid->addWidget(move_fwd_, 0, 0);
    dir_grid->addWidget(move_bwd_, 0, 1);
    dir_grid->addWidget(move_left_, 1, 0);
    dir_grid->addWidget(move_right_, 1, 1);
    move_outer->addLayout(dir_grid);
    auto *tgt_grid = new QGridLayout;
    tgt_grid->setContentsMargins(0, 0, 0, 0);
    tgt_grid->setHorizontalSpacing(4);
    target_x_spin_ = make_xy_spin(-4.5, 46.5, 26.0);
    target_y_spin_ = make_xy_spin(-25.5, 25.5, 0.0);
    tgt_grid->addWidget(new QLabel(QString::fromUtf8("绿点 X")), 0, 0);
    tgt_grid->addWidget(target_x_spin_, 0, 1);
    tgt_grid->addWidget(new QLabel(QString::fromUtf8("Y")), 0, 2);
    tgt_grid->addWidget(target_y_spin_, 0, 3);
    move_outer->addLayout(tgt_grid);
    move_target_ = new QPushButton(QString::fromUtf8("将杯子移至绿点目标"));
    move_target_->setMinimumHeight(30);
    move_target_->setStyleSheet(colored_btn_style("#1b7f4b"));
    move_target_->setEnabled(false);
    move_outer->addWidget(move_target_);
    move_box_->hide();

    mouth_box_ = new QGroupBox(QString::fromUtf8("送杯到嘴边（腕部 3D 识别 / 假人拖拽）"), this);
    auto *mouth_outer = new QVBoxLayout(mouth_box_);
    mouth_outer->setContentsMargins(6, 4, 6, 4);
    mouth_outer->setSpacing(4);
    head_track_status_ = new QLabel(QString::fromUtf8("头部定位：手动/假人坐标（双相机真机支持腕部 3D 识别）"));
    head_track_status_->setWordWrap(true);
    head_track_status_->setStyleSheet("color:#555;font-size:11px;font-weight:bold;");
    mouth_outer->addWidget(head_track_status_);
    auto *head_row = new QHBoxLayout;
    head_row->setContentsMargins(0, 0, 0, 0);
    head_row->setSpacing(4);
    locate_head_ = new QPushButton(QString::fromUtf8("腕部识别头部"));
    locate_head_->setMinimumHeight(28);
    locate_head_->setStyleSheet(colored_btn_style("#00695c"));
    locate_head_->setToolTip(QString::fromUtf8("抬臂至正面观测位，使用腕部 RealSense D435i 深度相机锁定嘴部 3D 坐标并同步 RViz 假人"));
    locate_head_->setEnabled(false);
    auto_locate_head_ = new QCheckBox(QString::fromUtf8("送杯前自动识别"));
    auto_locate_head_->setChecked(true);
    auto_locate_head_->setToolTip(QString::fromUtf8("真机双相机模式下，送杯前自动用腕部 D435i 扫描锁定嘴部位置（15 秒内已锁定则直接复用）"));
    head_row->addWidget(locate_head_, 1);
    head_row->addWidget(auto_locate_head_);
    mouth_outer->addLayout(head_row);
    auto *mouth_grid = new QGridLayout;
    mouth_grid->setContentsMargins(0, 0, 0, 0);
    mouth_grid->setHorizontalSpacing(4);
    mouth_grid->setVerticalSpacing(3);
    mouth_x_spin_ = make_xy_spin(25.0, 110.0, 52.0);
    mouth_y_spin_ = make_xy_spin(-50.0, 50.0, 0.0);
    mouth_z_spin_ = make_xy_spin(15.0, 78.0, 30.0);
    mouth_dist_spin_ = make_xy_spin(6.0, 18.0, 10.0);
    mouth_grid->addWidget(new QLabel(QString::fromUtf8("嘴部 X")), 0, 0);
    mouth_grid->addWidget(mouth_x_spin_, 0, 1);
    mouth_grid->addWidget(new QLabel(QString::fromUtf8("Y")), 0, 2);
    mouth_grid->addWidget(mouth_y_spin_, 0, 3);
    mouth_grid->addWidget(new QLabel(QString::fromUtf8("高度 Z")), 1, 0);
    mouth_grid->addWidget(mouth_z_spin_, 1, 1);
    mouth_grid->addWidget(new QLabel(QString::fromUtf8("安全距")), 1, 2);
    mouth_grid->addWidget(mouth_dist_spin_, 1, 3);
    mouth_outer->addLayout(mouth_grid);
    auto *mouth_btns = new QHBoxLayout;
    mouth_btns->setContentsMargins(0, 0, 0, 0);
    mouth_btns->setSpacing(4);
    serve_mouth_ = new QPushButton(QString::fromUtf8("送杯到嘴边"));
    serve_mouth_->setMinimumHeight(32);
    serve_mouth_->setStyleSheet(colored_btn_style("#1565c0"));
    serve_mouth_->setEnabled(false);
    retract_mouth_ = new QPushButton(QString::fromUtf8("安全缩回"));
    retract_mouth_->setMinimumHeight(32);
    retract_mouth_->setEnabled(false);
    mouth_btns->addWidget(serve_mouth_);
    mouth_btns->addWidget(retract_mouth_);
    mouth_outer->addLayout(mouth_btns);
    auto *mouth_hint = new QLabel(QString::fromUtf8("近脸区域自动限速 ≤0.18 rad/s · 头颈防碰撞"));
    mouth_hint->setStyleSheet("color:#555;font-size:11px;");
    mouth_outer->addWidget(mouth_hint);
    mouth_box_->hide();

    pour_box_ = new QGroupBox(QString::fromUtf8("自动倒水（双杯 A / B）"), this);
    auto *pour_outer = new QVBoxLayout(pour_box_);
    pour_outer->setContentsMargins(6, 4, 6, 4);
    pour_outer->setSpacing(4);
    pour_status_label_ = new QLabel(QString::fromUtf8("双杯状态：等待顶视相机识别 A、B 两个杯子"));
    pour_status_label_->setWordWrap(true);
    pour_status_label_->setStyleSheet("color:#555;font-size:11px;font-weight:bold;");
    pour_outer->addWidget(pour_status_label_);
    auto *pour_btns = new QHBoxLayout;
    pour_btns->setContentsMargins(0, 0, 0, 0);
    pour_btns->setSpacing(4);
    pour_ab_ = new QPushButton(QString::fromUtf8("A → B 倒水"));
    pour_ab_->setMinimumHeight(32);
    pour_ab_->setStyleSheet(colored_btn_style("#2e7d32"));
    pour_ab_->setToolTip(QString::fromUtf8("真机先用腕部相机分别对准 B、A 两杯，再将 A 杯的水缓慢倒入 B 杯并放回原位"));
    pour_ab_->setEnabled(false);
    pour_ba_ = new QPushButton(QString::fromUtf8("B → A 倒水"));
    pour_ba_->setMinimumHeight(32);
    pour_ba_->setStyleSheet(colored_btn_style("#0277bd"));
    pour_ba_->setToolTip(QString::fromUtf8("真机先用腕部相机分别对准 A、B 两杯，再将 B 杯的水缓慢倒入 A 杯并放回原位"));
    pour_ba_->setEnabled(false);
    pour_btns->addWidget(pour_ab_);
    pour_btns->addWidget(pour_ba_);
    pour_outer->addLayout(pour_btns);
    auto *pour_grid = new QGridLayout;
    pour_grid->setContentsMargins(0, 0, 0, 0);
    pour_grid->setHorizontalSpacing(4);
    pour_grid->setVerticalSpacing(3);
    pour_tilt_spin_ = new QDoubleSpinBox;
    pour_tilt_spin_->setRange(45.0, 105.0);
    pour_tilt_spin_->setSingleStep(5.0);
    pour_tilt_spin_->setDecimals(0);
    pour_tilt_spin_->setSuffix(QString::fromUtf8(" °"));
    pour_tilt_spin_->setValue(95.0);
    pour_tilt_spin_->setToolTip(QString::fromUtf8("最大倾倒角度（45°～105°，默认 95°）"));
    pour_radial_spin_ = new QDoubleSpinBox;
    pour_radial_spin_->setRange(-60.0, 60.0);
    pour_radial_spin_->setSingleStep(2.0);
    pour_radial_spin_->setDecimals(1);
    pour_radial_spin_->setSuffix(QString::fromUtf8(" mm"));
    pour_radial_spin_->setValue(-18.0);
    pour_radial_spin_->setToolTip(QString::fromUtf8("倒水高位径向微调（负值=靠近底座，抵消高位重力下垂外摆；默认 -18 mm）"));
    pour_grid->addWidget(new QLabel(QString::fromUtf8("倾角")), 0, 0);
    pour_grid->addWidget(pour_tilt_spin_, 0, 1);
    pour_grid->addWidget(new QLabel(QString::fromUtf8("径向补偿")), 0, 2);
    pour_grid->addWidget(pour_radial_spin_, 0, 3);
    pour_outer->addLayout(pour_grid);
    auto *pour_hint = new QLabel(QString::fromUtf8("双杯腕部精对中 · 缓慢倾倒 + 1.5 s 沥水停顿 · 自动回正"));
    pour_hint->setWordWrap(true);
    pour_hint->setStyleSheet("color:#555;font-size:11px;");
    pour_outer->addWidget(pour_hint);
    pour_box_->hide();

    llm_box_ = new QGroupBox(QString::fromUtf8("本地大模型自然语言控制（Ollama）"), this);
    auto *llm_outer = new QVBoxLayout(llm_box_);
    llm_outer->setContentsMargins(6, 4, 6, 4);
    llm_outer->setSpacing(4);
    auto *llm_row = new QHBoxLayout;
    llm_row->setContentsMargins(0, 0, 0, 0);
    llm_row->setSpacing(4);
    llm_input_ = new QLineEdit(llm_box_);
    llm_input_->setMinimumHeight(30);
    llm_input_->setPlaceholderText(QString::fromUtf8("输入自然语言指令，回车发送（如：交换两杯位置 / 举高10cm）"));
    llm_input_->setClearButtonEnabled(true);
    llm_send_ = new QPushButton(QString::fromUtf8("发送"));
    llm_send_->setMinimumHeight(30);
    llm_send_->setFixedWidth(50);
    llm_send_->setStyleSheet(colored_btn_style("#1565c0"));
    llm_send_->setEnabled(false);
    llm_voice_ = new QPushButton(QString::fromUtf8("🎤 语音"));
    llm_voice_->setMinimumHeight(30);
    llm_voice_->setFixedWidth(68);
    llm_voice_->setStyleSheet(colored_btn_style("#6a1b9a"));
    llm_voice_->setToolTip(QString::fromUtf8("复用本地 Whisper 离线语音识别，说完自动输入大模型执行"));
    llm_voice_->setEnabled(false);
    llm_row->addWidget(llm_input_, 1);
    llm_row->addWidget(llm_send_);
    llm_row->addWidget(llm_voice_);
    llm_outer->addLayout(llm_row);
    llm_cancel_ = new QPushButton(QString::fromUtf8("中止执行"));
    llm_cancel_->setMinimumHeight(28);
    llm_cancel_->setStyleSheet(colored_btn_style("#c62828"));
    llm_cancel_->setEnabled(false);
    llm_cancel_->hide();
    llm_outer->addWidget(llm_cancel_);
    llm_status_label_ = new QLabel(QString::fromUtf8("大模型状态：等待本地 LLM 节点就绪…"));
    llm_status_label_->setWordWrap(true);
    llm_status_label_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    llm_status_label_->setStyleSheet("color:#1565c0;font-weight:bold;font-size:11px;");
    llm_outer->addWidget(llm_status_label_);
    llm_box_->hide();

    voice_box_ = new QGroupBox(QString::fromUtf8("英文语音控制（端侧 Whisper）"), this);
    auto *voice_outer = new QVBoxLayout(voice_box_);
    voice_outer->setContentsMargins(6, 4, 6, 4);
    voice_outer->setSpacing(4);
    auto *voice_btns = new QHBoxLayout;
    voice_btns->setContentsMargins(0, 0, 0, 0);
    voice_btns->setSpacing(4);
    voice_listen_ = new QPushButton(QString::fromUtf8("按一下说话"));
    voice_listen_->setMinimumHeight(30);
    voice_listen_->setStyleSheet(colored_btn_style("#6a1b9a"));
    voice_listen_->setEnabled(false);
    voice_cont_ = new QPushButton(QString::fromUtf8("持续免手监听"));
    voice_cont_->setMinimumHeight(30);
    voice_cont_->setEnabled(false);
    voice_btns->addWidget(voice_listen_);
    voice_btns->addWidget(voice_cont_);
    voice_outer->addLayout(voice_btns);
    voice_status_label_ = new QLabel(QString::fromUtf8("语音状态：等待离线 Whisper 就绪…"));
    voice_status_label_->setWordWrap(true);
    voice_status_label_->setStyleSheet("color:#4a148c;font-weight:bold;font-size:11px;");
    voice_outer->addWidget(voice_status_label_);
    auto *voice_hint = new QLabel(QString::fromUtf8("口令：drink / retract / tray / target / left·right·forward·back [N cm] / home / stop"));
    voice_hint->setWordWrap(true);
    voice_hint->setStyleSheet("color:#555;font-size:10px;");
    voice_outer->addWidget(voice_hint);
    voice_box_->hide();

    vision_box_ = new QGroupBox(QString::fromUtf8("手势与面部控制（前置相机）"), this);
    auto *vision_outer = new QVBoxLayout(vision_box_);
    vision_outer->setContentsMargins(6, 4, 6, 4);
    vision_outer->setSpacing(4);
    auto *vision_btns = new QHBoxLayout;
    vision_btns->setContentsMargins(0, 0, 0, 0);
    vision_btns->setSpacing(4);
    vision_gesture_ = new QPushButton(QString::fromUtf8("开启手势控制"));
    vision_gesture_->setMinimumHeight(30);
    vision_gesture_->setEnabled(false);
    vision_face_ = new QPushButton(QString::fromUtf8("开启面部控制"));
    vision_face_->setMinimumHeight(30);
    vision_face_->setEnabled(false);
    vision_btns->addWidget(vision_gesture_);
    vision_btns->addWidget(vision_face_);
    vision_outer->addLayout(vision_btns);
    vision_status_label_ = new QLabel(QString::fromUtf8("视觉控制：等待前置视觉节点就绪…"));
    vision_status_label_->setWordWrap(true);
    vision_status_label_->setStyleSheet("color:#00695c;font-weight:bold;font-size:11px;");
    vision_outer->addWidget(vision_status_label_);
    auto *vision_hint = new QLabel(QString::fromUtf8(
      "手势：✋急停 ✊解锁 👍送嘴 👌缩回 ✌️托盘 ☝👇👈👉四向 3️⃣归位\n"
      "面部：张嘴保持=送嘴 · 摇头=缩回/急停 · 点头=夹杯到托盘"));
    vision_hint->setWordWrap(true);
    vision_hint->setStyleSheet("color:#555;font-size:10px;");
    vision_outer->addWidget(vision_hint);
    vision_box_->hide();

    scan_box_ = new QGroupBox(QString::fromUtf8("单开关扫描模式（空格触发）"), this);
    auto *scan_outer = new QVBoxLayout(scan_box_);
    scan_outer->setContentsMargins(6, 4, 6, 4);
    scan_outer->setSpacing(4);
    auto *scan_ctrl = new QHBoxLayout;
    scan_ctrl->setContentsMargins(0, 0, 0, 0);
    scan_ctrl->setSpacing(4);
    scan_toggle_ = new QPushButton(QString::fromUtf8("开启单开关扫描"));
    scan_toggle_->setMinimumHeight(30);
    scan_toggle_->setStyleSheet(colored_btn_style("#e65100"));
    scan_slower_ = new QPushButton(QString::fromUtf8("慢"));
    scan_slower_->setFixedSize(34, 30);
    scan_slower_->setToolTip(QString::fromUtf8("放慢扫描速度 (+0.3 秒)"));
    scan_interval_label_ = new QLabel(QString::fromUtf8("1.2 s"));
    scan_interval_label_->setAlignment(Qt::AlignCenter);
    scan_interval_label_->setMinimumWidth(42);
    scan_interval_label_->setStyleSheet("font-weight:bold;color:#333;");
    scan_faster_ = new QPushButton(QString::fromUtf8("快"));
    scan_faster_->setFixedSize(34, 30);
    scan_faster_->setToolTip(QString::fromUtf8("加快扫描速度 (-0.3 秒)"));
    scan_ctrl->addWidget(scan_toggle_, 1);
    scan_ctrl->addWidget(scan_slower_);
    scan_ctrl->addWidget(scan_interval_label_);
    scan_ctrl->addWidget(scan_faster_);
    scan_outer->addLayout(scan_ctrl);

    scan_banner_ = new QLabel(QString::fromUtf8(
      "两级扫描：先扫描大模块，按「空格键」进入后再扫描模块内选项（运动中按空格立即急停）"));
    scan_banner_->setWordWrap(true);
    scan_banner_->setAlignment(Qt::AlignCenter);
    scan_banner_->setStyleSheet(
      "background:#fff3e0;color:#bf360c;border:1px solid #ffb74d;"
      "border-radius:4px;padding:4px;font-weight:bold;font-size:11px;");
    scan_outer->addWidget(scan_banner_);

    scan_items_widget_ = new QWidget(scan_box_);
    auto *scan_grid = new QGridLayout(scan_items_widget_);
    scan_grid->setContentsMargins(0, 0, 0, 0);
    scan_grid->setHorizontalSpacing(4);
    scan_grid->setVerticalSpacing(4);
    for (int i = 0; i < 8; ++i) {
      auto *tile = new QLabel(scan_items_widget_);
      tile->setAlignment(Qt::AlignCenter);
      tile->setMinimumHeight(28);
      tile->setWordWrap(true);
      scan_grid->addWidget(tile, i / 2, i % 2);
      scan_tiles_.push_back(tile);
    }
    scan_items_widget_->hide();
    scan_outer->addWidget(scan_items_widget_);
    scan_box_->hide();

    layout->addWidget(mode_controls_);
    layout->addWidget(llm_box_);
    layout->addWidget(voice_box_);
    layout->addWidget(vision_box_);
    layout->addWidget(scan_box_);
    layout->addWidget(mouth_box_);
    layout->addWidget(pour_box_);
    layout->addWidget(move_box_);
    layout->addWidget(scene_box_);
    layout->addWidget(grasp_box_);
    layout->addWidget(run_);
    layout->addWidget(return_);
    layout->addWidget(stop_);
    layout->addWidget(home_);
    layout->addWidget(release_);
    layout->addWidget(power_controls_);
    state_ = new QLabel(QString::fromUtf8("等待控制器状态"));
    state_->setWordWrap(true);
    result_ = new QLabel;
    result_->setWordWrap(true);
    layout->addWidget(state_);
    layout->addWidget(result_);
    hint_ = new QLabel(QString::fromUtf8("回零前确保路径无人、无障碍物。\n软件停止不能替代硬件急停。\n复位结束后，确认安全再解除锁止。\n解除后允许新指令；故障或失能须检查并重启。"));
    hint_->setWordWrap(true);
    layout->addWidget(hint_);
    layout->addStretch();
    // Prevent Qt from shifting focus to widgets further down the QScrollArea when a clicked
    // button is temporarily disabled (which otherwise causes the panel to auto-scroll).
    for (auto *btn : content->findChildren<QPushButton *>()) {
      btn->setFocusPolicy(Qt::NoFocus);
    }
    for (auto *btn : {
      serve_mouth_, locate_head_, retract_mouth_,
      pour_ab_, pour_ba_,
      move_fwd_, move_bwd_, move_left_, move_right_, move_target_,
      run_, return_, stop_,
      voice_listen_, voice_cont_, vision_gesture_, vision_face_,
      reset_scene_, random_scene_
    }) {
      if (btn) btn_base_styles_[btn] = btn->styleSheet();
    }
    // Disable mouse-wheel edits on all spinboxes and combo boxes so scrolling the
    // panel with the wheel never accidentally alters coordinates, offsets, or modes.
    auto *no_wheel = new NoWheelFilter(content);
    for (auto *sp : content->findChildren<QAbstractSpinBox *>()) {
      sp->setFocusPolicy(Qt::StrongFocus);
      sp->installEventFilter(no_wheel);
    }
    for (auto *cb : content->findChildren<QComboBox *>()) {
      cb->setFocusPolicy(Qt::StrongFocus);
      cb->installEventFilter(no_wheel);
    }
    node_ = std::make_shared<rclcpp::Node>("rebotarm_rviz_safety", rclcpp::NodeOptions().use_global_arguments(false));
    executor_.add_node(node_);
    connect(namespace_, &QLineEdit::editingFinished, this, [this]() {
      if (namespace_->text() != bound_namespace_) { bind(); Q_EMIT configChanged(); }
    });
    connect(stop_, &QPushButton::clicked, this, [this]() { send(stop_client_); });
    connect(home_, &QPushButton::clicked, this, [this]() { send(home_client_); });
    connect(run_, &QPushButton::clicked, this, [this]() { start_transfer(); });
    connect(return_, &QPushButton::clicked, this, [this]() { send(return_client_); });
    connect(release_, &QPushButton::clicked, this, [this]() { send(release_client_); });
    connect(pitch_mode_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int index) {
      if (index == 0 && has_recommended_) {
        const QSignalBlocker blocker(pitch_spin_);
        pitch_spin_->setValue(recommended_pitch_);
      }
      update_strategy_hint();
      apply_grasp_params();
    });
    connect(pitch_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      update_strategy_hint();
      if (pitch_mode_->currentIndex() == 1) apply_grasp_params();
    });
    connect(grasp_radial_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_grasp_params();
    });
    connect(grasp_z_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_grasp_params();
    });
    connect(place_z_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_grasp_params();
    });
    connect(grasp_close_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_grasp_params();
    });
    connect(speed_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_grasp_params();
    });
    connect(cup_x_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_scene_positions();
    });
    connect(cup_y_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_scene_positions();
    });
    connect(tray_x_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_scene_positions();
    });
    connect(tray_y_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_scene_positions();
    });
    connect(reset_scene_, &QPushButton::clicked, this, [this]() {
      const QSignalBlocker b1(cup_x_spin_), b2(cup_y_spin_), b3(tray_x_spin_), b4(tray_y_spin_);
      cup_x_spin_->setValue(32.0);
      cup_y_spin_->setValue(-13.5);
      tray_x_spin_->setValue(35.0);
      tray_y_spin_->setValue(13.5);
      apply_scene_positions();
    });
    connect(random_scene_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(random_scene_client_);
    });
    connect(move_step_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_move_params();
    });
    connect(target_x_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_move_params();
    });
    connect(target_y_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_move_params();
    });
    connect(move_fwd_, &QPushButton::clicked, this, [this]() { start_move(move_fwd_client_); });
    connect(move_bwd_, &QPushButton::clicked, this, [this]() { start_move(move_bwd_client_); });
    connect(move_left_, &QPushButton::clicked, this, [this]() { start_move(move_left_client_); });
    connect(move_right_, &QPushButton::clicked, this, [this]() { start_move(move_right_client_); });
    connect(move_target_, &QPushButton::clicked, this, [this]() { start_move(move_target_client_); });
    connect(mouth_x_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_mouth_params();
    });
    connect(mouth_y_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_mouth_params();
    });
    connect(mouth_z_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_mouth_params();
    });
    connect(mouth_dist_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_mouth_params();
    });
    connect(locate_head_, &QPushButton::clicked, this, [this]() {
      send(locate_head_client_);
    });
    connect(auto_locate_head_, &QCheckBox::toggled, this, [this](bool checked) {
      apply_auto_locate_head(checked);
    });
    connect(serve_mouth_, &QPushButton::clicked, this, [this]() {
      if (stop_only_ && set_params_client_ && set_params_client_->service_is_ready()) {
        apply_mouth_params([this]() { send(serve_mouth_client_); });
      } else {
        send(serve_mouth_client_);
      }
    });
    connect(retract_mouth_, &QPushButton::clicked, this, [this]() {
      send(retract_mouth_client_);
    });
    connect(pour_tilt_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_pour_params();
    });
    connect(pour_radial_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
      apply_pour_params();
    });
    connect(pour_ab_, &QPushButton::clicked, this, [this]() { start_pour(pour_ab_client_); });
    connect(pour_ba_, &QPushButton::clicked, this, [this]() { start_pour(pour_ba_client_); });
    connect(llm_send_, &QPushButton::clicked, this, [this]() { send_llm_prompt(); });
    connect(llm_input_, &QLineEdit::returnPressed, this, [this]() { send_llm_prompt(); });
    connect(llm_voice_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(voice_listen_llm_client_);
    });
    connect(llm_cancel_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(llm_cancel_client_);
    });
    connect(voice_listen_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(voice_listen_client_);
    });
    connect(voice_cont_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(voice_cont_client_);
    });
    connect(vision_gesture_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(vision_gesture_client_);
    });
    connect(vision_face_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(vision_face_client_);
    });
    connect(scan_toggle_, &QPushButton::clicked, this, [this]() {
      set_scan_enabled(!scan_enabled_);
    });
    connect(scan_slower_, &QPushButton::clicked, this, [this]() {
      scan_interval_ms_ = std::min(3000, scan_interval_ms_ + 300);
      scan_interval_label_->setText(QString::fromUtf8("%1 s").arg(scan_interval_ms_ / 1000.0, 0, 'f', 1));
      if (scan_timer_->isActive()) scan_timer_->setInterval(scan_interval_ms_);
    });
    connect(scan_faster_, &QPushButton::clicked, this, [this]() {
      scan_interval_ms_ = std::max(600, scan_interval_ms_ - 300);
      scan_interval_label_->setText(QString::fromUtf8("%1 s").arg(scan_interval_ms_ / 1000.0, 0, 'f', 1));
      if (scan_timer_->isActive()) scan_timer_->setInterval(scan_interval_ms_);
    });
    scan_timer_ = new QTimer(this);
    connect(scan_timer_, &QTimer::timeout, this, [this]() {
      advance_scan();
    });
    connect(enable_, &QPushButton::clicked, this, [this]() {
      if (!pending_) send(enable_client_);
    });
    connect(disable_, &QPushButton::clicked, this, [this]() {
      if (pending_) return;
      const auto choice = QMessageBox::question(this, QString::fromUtf8("确认电机失能"),
        QString::fromUtf8("失能后机械臂会失去保持力矩。确认机械臂已有可靠支撑，夹爪没有悬空载荷。"),
        QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);
      if (choice == QMessageBox::Yes && disable_->isEnabled() && !pending_) send(disable_client_);
    });
    connect(connect_hw_, &QPushButton::clicked, this, [this]() {
      if (pending_) return;
      const bool use_dual = hw_camera_mode_->currentData().toString() == "dual";
      const QString mode_text = use_dual
        ? QString::fromUtf8("双相机（顶视 ArUco + 腕部 IBVS）")
        : QString::fromUtf8("单相机（纯顶视 ArUco）");
      const auto choice = QMessageBox::question(this, QString::fromUtf8("确认连接真机"),
        QString::fromUtf8("即将以「%1」模式连接 B601 DM 真机。\n请确认 24V 电源、USB 串口及所需相机已连接，且桌面工作区安全。").arg(mode_text),
        QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);
      auto target_client = use_dual ? connect_hw_dual_client_ : connect_hw_overhead_client_;
      if (choice == QMessageBox::Yes && connect_hw_->isEnabled() && !pending_) send(target_client, 25);
    });
    connect(switch_sim_, &QPushButton::clicked, this, [this]() {
      if (pending_) return;
      const auto choice = QMessageBox::question(this, QString::fromUtf8("确认切回仿真"),
        QString::fromUtf8("将先软件停止真机并断开驱动，随后切回纯仿真模式。确认继续？"),
        QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);
      if (choice == QMessageBox::Yes && switch_sim_->isEnabled() && !pending_) send(switch_sim_client_, 15);
    });
    bind();
    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, [this]() {
      executor_.spin_some(std::chrono::milliseconds(2));
      stop_->setEnabled(stop_client_ && stop_client_->service_is_ready());
      home_->setEnabled(home_client_ && home_client_->service_is_ready());
      const auto now = std::chrono::steady_clock::now();
      if (mode_switching_ && now > mode_switch_deadline_) {
        mode_switching_ = false;
      }
      const bool fresh = !mode_switching_ && (now - last_state_ <= std::chrono::seconds(2));
      const bool idle = fresh && idle_ && !pending_;
      const bool can_move = idle && (!hardware_ || (enabled_ && control_active_));
      const bool can_table_task = can_move && !holding_at_mouth_;
      const bool editable = !pending_ && (!fresh || idle_);
      pitch_mode_->setEnabled(editable);
      pitch_spin_->setEnabled(editable && pitch_mode_->currentIndex() == 1);
      grasp_radial_spin_->setEnabled(editable);
      grasp_z_spin_->setEnabled(editable);
      place_z_spin_->setEnabled(editable);
      grasp_close_spin_->setEnabled(editable);
      speed_spin_->setEnabled(editable);
      const bool show_scene = stop_only_ && scene_editable_ && !hardware_;
      scene_box_->setVisible(show_scene);
      const bool scene_ready = show_scene && editable && !holding_at_mouth_ && set_params_client_ && set_params_client_->service_is_ready();
      cup_x_spin_->setEnabled(scene_ready);
      cup_y_spin_->setEnabled(scene_ready);
      tray_x_spin_->setEnabled(scene_ready);
      tray_y_spin_->setEnabled(scene_ready);
      reset_scene_->setEnabled(scene_ready);
      random_scene_->setEnabled(show_scene && editable && !holding_at_mouth_ && random_scene_client_ && random_scene_client_->service_is_ready());
      move_step_spin_->setEnabled(editable);
      target_x_spin_->setEnabled(editable);
      target_y_spin_->setEnabled(editable);
      move_fwd_->setEnabled(can_table_task && move_fwd_client_ && move_fwd_client_->service_is_ready());
      move_bwd_->setEnabled(can_table_task && move_bwd_client_ && move_bwd_client_->service_is_ready());
      move_left_->setEnabled(can_table_task && move_left_client_ && move_left_client_->service_is_ready());
      move_right_->setEnabled(can_table_task && move_right_client_ && move_right_client_->service_is_ready());
      move_target_->setEnabled(can_table_task && move_target_client_ && move_target_client_->service_is_ready());
      mouth_x_spin_->setEnabled(editable && !holding_at_mouth_);
      mouth_y_spin_->setEnabled(editable && !holding_at_mouth_);
      mouth_z_spin_->setEnabled(editable && !holding_at_mouth_);
      mouth_dist_spin_->setEnabled(editable && !holding_at_mouth_);
      locate_head_->setEnabled(can_table_task && locate_head_client_ && locate_head_client_->service_is_ready());
      auto_locate_head_->setEnabled(editable && !holding_at_mouth_);
      serve_mouth_->setEnabled(can_table_task && serve_mouth_client_ && serve_mouth_client_->service_is_ready());
      retract_mouth_->setEnabled(can_move && retract_mouth_client_ && retract_mouth_client_->service_is_ready());
      set_button_base_style(retract_mouth_, holding_at_mouth_ ? colored_btn_style("#e65100") : QString());
      pour_tilt_spin_->setEnabled(editable && !holding_at_mouth_);
      pour_radial_spin_->setEnabled(editable && !holding_at_mouth_);
      pour_ab_->setEnabled(can_table_task && pour_ab_client_ && pour_ab_client_->service_is_ready());
      pour_ba_->setEnabled(can_table_task && pour_ba_client_ && pour_ba_client_->service_is_ready());
      const bool llm_cancel_ready = llm_cancel_client_ && llm_cancel_client_->service_is_ready();
      const bool voice_llm_ready = voice_listen_llm_client_ && voice_listen_llm_client_->service_is_ready();
      const bool llm_node_ready = llm_state_seen_ || llm_cancel_ready;
      if (stop_only_) llm_box_->setVisible(llm_node_ready);
      const bool can_send_llm = llm_node_ready && llm_ready_ && llm_prompt_pub_ != nullptr;
      llm_input_->setEnabled(llm_node_ready);
      llm_send_->setEnabled(can_send_llm && !llm_input_->text().trimmed().isEmpty());
      llm_voice_->setVisible(voice_llm_ready);
      llm_voice_->setEnabled(!pending_ && llm_ready_ && voice_model_ready_ && !voice_continuous_ && voice_llm_ready);
      llm_voice_->setText(voice_llm_listening_ ? QString::fromUtf8("聆听中…") : QString::fromUtf8("🎤 语音"));
      set_button_base_style(llm_voice_, colored_btn_style(voice_llm_listening_ ? "#c62828" : "#6a1b9a"));
      llm_cancel_->setVisible(llm_busy_);
      llm_cancel_->setEnabled(!pending_ && llm_busy_ && llm_cancel_ready);
      const bool voice_listen_ready = voice_listen_client_ && voice_listen_client_->service_is_ready();
      const bool voice_cont_ready = voice_cont_client_ && voice_cont_client_->service_is_ready();
      if (stop_only_) voice_box_->setVisible(voice_listen_ready || voice_cont_ready);
      voice_listen_->setEnabled(!pending_ && voice_model_ready_ && !voice_continuous_ && voice_listen_ready);
      voice_cont_->setEnabled(!pending_ && voice_model_ready_ && voice_cont_ready);
      voice_cont_->setText(voice_continuous_ ? QString::fromUtf8("停止持续监听") : QString::fromUtf8("持续免手监听"));
      set_button_base_style(voice_cont_, voice_continuous_ ? colored_btn_style("#2e7d32") : QString());
      const bool vg_ready = vision_gesture_client_ && vision_gesture_client_->service_is_ready();
      const bool vf_ready = vision_face_client_ && vision_face_client_->service_is_ready();
      if (stop_only_) vision_box_->setVisible(vg_ready || vf_ready);
      vision_gesture_->setEnabled(!pending_ && vg_ready);
      vision_face_->setEnabled(!pending_ && vf_ready);
      vision_gesture_->setText(vision_gesture_on_ ? QString::fromUtf8("关闭手势控制") : QString::fromUtf8("开启手势控制"));
      set_button_base_style(vision_gesture_, colored_btn_style(vision_gesture_on_ ? "#2e7d32" : "#00695c"));
      vision_face_->setText(vision_face_on_ ? QString::fromUtf8("关闭面部控制") : QString::fromUtf8("开启面部控制"));
      set_button_base_style(vision_face_, colored_btn_style(vision_face_on_ ? "#2e7d32" : "#1565c0"));
      run_->setEnabled(can_table_task && run_client_ && run_client_->service_is_ready());
      return_->setEnabled(can_move && return_client_ && return_client_->service_is_ready());
      enable_->setEnabled(idle && hardware_ && !enabled_ && enable_client_ && enable_client_->service_is_ready());
      disable_->setEnabled(idle && hardware_ && enabled_ && disable_client_ && disable_client_->service_is_ready());
      const bool dual_ready = connect_hw_dual_client_ && connect_hw_dual_client_->service_is_ready();
      const bool overhead_ready = connect_hw_overhead_client_ && connect_hw_overhead_client_->service_is_ready();
      const bool sim_ready = switch_sim_client_ && switch_sim_client_->service_is_ready();
      const bool mode_mgr_ready = dual_ready || overhead_ready || sim_ready;
      if (stop_only_) mode_controls_->setVisible(mode_mgr_ready);
      const bool selected_dual = hw_camera_mode_->currentData().toString() == "dual";
      const bool selected_hw_ready = selected_dual ? dual_ready : overhead_ready;
      hw_camera_mode_->setEnabled(!pending_ && !mode_switching_ && mode_mgr_ready);
      connect_hw_->setText(hardware_ ? QString::fromUtf8("应用相机模式") : QString::fromUtf8("连接真机"));
      connect_hw_->setEnabled(!pending_ && !mode_switching_ && selected_hw_ready);
      switch_sim_->setEnabled(!pending_ && !mode_switching_ && hardware_ && sim_ready);
      const bool can_release = fresh && releasable_ && !pending_ && release_client_ && release_client_->service_is_ready();
      release_->setEnabled(can_release);
      set_style_if_changed(release_, can_release ? colored_btn_style("#e65100") : QString());
      refresh_error_banner(fresh);
      if (stop_only_) {
        update_scan_ui(fresh);
      }
      if (mode_switching_) {
        state_->setText(mode_switch_text_);
      } else if (now - last_state_ > std::chrono::seconds(2)) {
        state_->setText(QString::fromUtf8("控制器状态不可用或已过期"));
      }
      if (pending_ && std::chrono::steady_clock::now() > deadline_) {
        pending_client_->remove_pending_request(pending_id_);
        pending_ = false;
        result_->setText(pending_client_ == stop_client_
          ? QString::fromUtf8("未确认停止，请使用物理急停") : QString::fromUtf8("请求超时"));
      }
    });
    timer_->start(30);
  }
  ~SafetyPanel() override {
    if (scan_enabled_ && qApp) qApp->removeEventFilter(this);
    if (scan_timer_) scan_timer_->stop();
    // QWidget teardown can emit editingFinished after ROS members are destroyed.
    QObject::disconnect(namespace_, nullptr, this, nullptr);
    QObject::disconnect(pitch_mode_, nullptr, this, nullptr);
    QObject::disconnect(pitch_spin_, nullptr, this, nullptr);
    QObject::disconnect(grasp_radial_spin_, nullptr, this, nullptr);
    QObject::disconnect(grasp_z_spin_, nullptr, this, nullptr);
    QObject::disconnect(place_z_spin_, nullptr, this, nullptr);
    QObject::disconnect(grasp_close_spin_, nullptr, this, nullptr);
    QObject::disconnect(speed_spin_, nullptr, this, nullptr);
    QObject::disconnect(cup_x_spin_, nullptr, this, nullptr);
    QObject::disconnect(cup_y_spin_, nullptr, this, nullptr);
    QObject::disconnect(tray_x_spin_, nullptr, this, nullptr);
    QObject::disconnect(tray_y_spin_, nullptr, this, nullptr);
    QObject::disconnect(move_step_spin_, nullptr, this, nullptr);
    QObject::disconnect(target_x_spin_, nullptr, this, nullptr);
    QObject::disconnect(target_y_spin_, nullptr, this, nullptr);
    QObject::disconnect(mouth_x_spin_, nullptr, this, nullptr);
    QObject::disconnect(mouth_y_spin_, nullptr, this, nullptr);
    QObject::disconnect(mouth_z_spin_, nullptr, this, nullptr);
    QObject::disconnect(mouth_dist_spin_, nullptr, this, nullptr);
    QObject::disconnect(pour_tilt_spin_, nullptr, this, nullptr);
    QObject::disconnect(pour_radial_spin_, nullptr, this, nullptr);
    QObject::disconnect(timer_, nullptr, this, nullptr);
    timer_->stop();
    executor_.remove_node(node_);
  }
  void save(rviz_common::Config config) const override {
    Panel::save(config);
    config.mapSetValue("Arm Namespace", namespace_->text());
    config.mapSetValue("Stop Only", stop_only_ ? "true" : "false");
  }
  void load(const rviz_common::Config &config) override {
    Panel::load(config);
    QString value;
    stop_only_ = config.mapGetString("Stop Only", &value) && value == "true";
    if (stop_only_) {
      title_->setText(QString::fromUtf8("MoveIt 夹杯任务"));
      namespace_label_->hide();
      namespace_->hide();
      home_->hide();
      llm_box_->hide();
      voice_box_->hide();
      vision_box_->hide();
      scan_box_->show();
      grasp_box_->show();
      mouth_box_->show();
      pour_box_->show();
      move_box_->show();
      run_->show();
      return_->show();
      stop_->setText(QString::fromUtf8("急停（软件）"));
      release_->setText(QString::fromUtf8("解除软件锁止"));
      state_->setTextInteractionFlags(Qt::TextSelectableByMouse);
      hint_->setText(QString::fromUtf8("真机软件停止依赖控制器在线。\n现场保留物理急停。"));
    }
    if ((stop_only_ || !qEnvironmentVariableIsSet("REBOTARM_SAFETY_NAMESPACE")) && config.mapGetString("Arm Namespace", &value)) {
      namespace_->setText(value);
      bind();
    }
  }
  bool eventFilter(QObject *obj, QEvent *event) override {
    if (scan_enabled_ && stop_only_ && event->type() == QEvent::KeyPress) {
      auto *ke = static_cast<QKeyEvent *>(event);
      if (ke->key() == Qt::Key_Space && ke->modifiers() == Qt::NoModifier) {
        if (QApplication::activeModalWidget() != nullptr) {
          return Panel::eventFilter(obj, event);
        }
        if (auto *focus = QApplication::focusWidget()) {
          if (qobject_cast<QLineEdit *>(focus) != nullptr) {
            return Panel::eventFilter(obj, event);
          }
        }
        if (!ke->isAutoRepeat()) {
          trigger_scan_action();
        }
        return true;
      }
      if (ke->key() == Qt::Key_Escape && ke->modifiers() == Qt::NoModifier &&
          scan_level_ == ScanLevel::Items && QApplication::activeModalWidget() == nullptr) {
        if (!ke->isAutoRepeat()) {
          const auto now = std::chrono::steady_clock::now();
          const bool fresh = now - last_state_ <= std::chrono::seconds(2);
          const auto groups = build_scan_groups();
          exit_scan_group(groups, QString::fromUtf8("↩ 已返回大模块扫描"), now);
          update_scan_ui(fresh);
        }
        return true;
      }
    }
    return Panel::eventFilter(obj, event);
  }

private:
  using Trigger = std_srvs::srv::Trigger;
  using Client = rclcpp::Client<Trigger>;
  using SetParameters = rcl_interfaces::srv::SetParameters;
  using ParamClient = rclcpp::Client<SetParameters>;

  static QString colored_btn_style(const char *bg, const char *extra = "") {
    return QString::fromUtf8(
      "QPushButton{background:%1;color:white;font-weight:bold;%2}"
      "QPushButton:disabled{background:#bdbdbd;color:#eeeeee;}")
      .arg(QString::fromLatin1(bg), QString::fromLatin1(extra));
  }

  static void set_style_if_changed(QWidget *widget, const QString &css) {
    if (widget && widget->styleSheet() != css) {
      widget->setStyleSheet(css);
    }
  }

  void refresh_error_banner(bool fresh) {
    QString text;
    if (local_error_ && !local_error_text_.isEmpty()) {
      text = local_error_text_;
    } else if (!backend_error_reason_.isEmpty()) {
      text = QString::fromUtf8("出错原因：") + backend_error_reason_;
      if (stop_only_ && fresh && releasable_) {
        text += QString::fromUtf8("\n⚠ 已自动进入软件锁止，确认安全后请下滑点击「解除软件锁止」恢复操作");
      }
    } else if (stop_only_ && fresh && releasable_) {
      text = QString::fromUtf8("⚠ 已触发软件急停锁止，确认安全后请下滑点击「解除软件锁止」恢复操作");
    }
    if (!text.isEmpty()) {
      if (error_box_->text() != text) error_box_->setText(text);
      if (!error_box_->isVisible()) error_box_->show();
    } else if (error_box_->isVisible() || !error_box_->text().isEmpty()) {
      error_box_->clear();
      error_box_->hide();
    }
  }

  enum class ScanContext { Offline, Moving, Locked, HoldingAtMouth, Idle };
  enum class ScanLevel { Groups, Items };
  static constexpr int kScanMaxInnerCycles = 2;

  struct ScanItem {
    QString label;
    std::function<void()> invoke;
    QPushButton *button = nullptr;
    bool is_back = false;
  };

  struct ScanGroup {
    QString id;
    QString label;
    std::vector<QGroupBox *> boxes;
    std::vector<QPushButton *> group_buttons;
    std::vector<ScanItem> items;
  };

  void set_button_base_style(QPushButton *btn, const QString &css) {
    if (!btn) return;
    btn_base_styles_[btn] = css;
    if (!scan_enabled_ || !stop_only_) {
      set_style_if_changed(btn, css);
    }
  }

  static QString scan_group_box_style(bool entered) {
    if (entered) {
      return QString::fromUtf8(
        "QGroupBox{border:2px solid #1565c0;border-radius:5px;margin-top:8px;background:#f0f7ff;}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px;color:#0d47a1;font-weight:bold;}");
    }
    return QString::fromUtf8(
      "QGroupBox{border:2px solid #ef6c00;border-radius:5px;margin-top:8px;background:#fff8e1;}"
      "QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px;color:#e65100;font-weight:bold;}");
  }

  static QString scan_btn_highlight_style(const char *bg, const char *border) {
    return QString::fromUtf8(
      "QPushButton{background:%1;color:white;font-weight:bold;border:2px solid %2;}"
      "QPushButton:disabled{background:#bdbdbd;color:#eeeeee;}")
      .arg(QString::fromLatin1(bg), QString::fromLatin1(border));
  }

  void clear_scan_highlights() {
    for (auto *box : {mouth_box_, pour_box_, move_box_, voice_box_, vision_box_, scene_box_}) {
      set_style_if_changed(box, QString());
    }
    for (const auto &kv : btn_base_styles_) {
      set_style_if_changed(kv.first, kv.second);
    }
  }

  void apply_scan_highlights(
    const std::vector<QGroupBox *> &active_boxes,
    bool box_entered,
    const std::vector<QPushButton *> &group_btns,
    QPushButton *active_btn,
    bool level2_style,
    bool flashing) {
    std::set<QGroupBox *> box_set(active_boxes.begin(), active_boxes.end());
    const QString box_css = scan_group_box_style(box_entered);
    for (auto *box : {mouth_box_, pour_box_, move_box_, voice_box_, vision_box_, scene_box_}) {
      set_style_if_changed(box, box_set.count(box) ? box_css : QString());
    }
    std::set<QPushButton *> group_btn_set(group_btns.begin(), group_btns.end());
    for (const auto &kv : btn_base_styles_) {
      QPushButton *btn = kv.first;
      if (btn == active_btn) {
        if (flashing) {
          set_style_if_changed(btn, scan_btn_highlight_style("#2e7d32", "#1b5e20"));
        } else if (level2_style) {
          set_style_if_changed(btn, scan_btn_highlight_style("#1565c0", "#0d47a1"));
        } else {
          set_style_if_changed(btn, scan_btn_highlight_style("#ef6c00", "#bf360c"));
        }
      } else if (group_btn_set.count(btn)) {
        if (box_entered) {
          set_style_if_changed(btn, kv.second + QString::fromUtf8("QPushButton{border:2px solid #1565c0;}"));
        } else {
          set_style_if_changed(btn, scan_btn_highlight_style("#ef6c00", "#bf360c"));
        }
      } else {
        set_style_if_changed(btn, kv.second);
      }
    }
  }

  static int find_scan_group_index(const std::vector<ScanGroup> &groups, const QString &id) {
    if (id.isEmpty()) return -1;
    for (int i = 0; i < static_cast<int>(groups.size()); ++i) {
      if (groups[i].id == id) return i;
    }
    return -1;
  }

  void reset_scan_hierarchy() {
    scan_level_ = ScanLevel::Groups;
    scan_active_group_id_.clear();
    scan_group_index_ = 0;
    scan_item_index_ = 0;
    scan_inner_cycles_ = 0;
  }

  void exit_scan_group(
    const std::vector<ScanGroup> &groups,
    const QString &flash_text,
    std::chrono::steady_clock::time_point now) {
    const int cur_g = find_scan_group_index(groups, scan_active_group_id_);
    scan_level_ = ScanLevel::Groups;
    scan_active_group_id_.clear();
    scan_item_index_ = 0;
    scan_inner_cycles_ = 0;
    if (!groups.empty()) {
      scan_group_index_ = (cur_g >= 0) ? ((cur_g + 1) % static_cast<int>(groups.size())) : 0;
    } else {
      scan_group_index_ = 0;
    }
    scan_flash_until_ = now + std::chrono::milliseconds(450);
    scan_flash_text_ = flash_text;
    scan_flash_item_ = false;
    scan_timer_->start(scan_interval_ms_);
  }

  void set_scan_enabled(bool enabled) {
    if (scan_enabled_ == enabled) return;
    scan_enabled_ = enabled;
    reset_scan_hierarchy();
    scan_last_context_ = ScanContext::Offline;
    if (scan_enabled_) {
      if (qApp) qApp->installEventFilter(this);
      scan_timer_->start(scan_interval_ms_);
      scan_toggle_->setText(QString::fromUtf8("关闭单开关扫描"));
      scan_toggle_->setStyleSheet(colored_btn_style("#2e7d32"));
      result_->setText(QString::fromUtf8(
        "单开关两级扫描已开启：先按空格选中大模块，进入后再按空格触发模块内选项（运动中按空格立即急停）"));
    } else {
      if (qApp) qApp->removeEventFilter(this);
      scan_timer_->stop();
      scan_items_widget_->hide();
      clear_scan_highlights();
      scan_toggle_->setText(QString::fromUtf8("开启单开关扫描"));
      scan_toggle_->setStyleSheet(colored_btn_style("#e65100"));
      scan_banner_->setText(QString::fromUtf8(
        "两级扫描：先扫描大模块，按「空格键」进入后再扫描模块内选项（运动中按空格立即急停）"));
      scan_banner_->setStyleSheet(
        "background:#fff3e0;color:#bf360c;border:1px solid #ffb74d;"
        "border-radius:4px;padding:4px;font-weight:bold;font-size:11px;");
      result_->setText(QString::fromUtf8("已关闭单开关扫描模式"));
    }
    const bool fresh = std::chrono::steady_clock::now() - last_state_ <= std::chrono::seconds(2);
    update_scan_ui(fresh);
  }

  ScanContext current_scan_context(bool fresh) const {
    if (!fresh) return ScanContext::Offline;
    if (releasable_) return ScanContext::Locked;
    if (!idle_ || pending_) return ScanContext::Moving;
    if (hardware_ && (!enabled_ || !control_active_)) return ScanContext::Offline;
    if (holding_at_mouth_) return ScanContext::HoldingAtMouth;
    return ScanContext::Idle;
  }

  std::vector<ScanItem> build_holding_scan_items() {
    std::vector<ScanItem> items;
    items.push_back({QString::fromUtf8("安全缩回并放回"), [this]() { send(retract_mouth_client_); }, retract_mouth_, false});
    items.push_back({QString::fromUtf8("放回并归位"), [this]() { send(return_client_); }, return_, false});
    items.push_back({QString::fromUtf8("软件急停"), [this]() { send(stop_client_); }, stop_, false});
    return items;
  }

  std::vector<ScanGroup> build_scan_groups() {
    std::vector<ScanGroup> groups;
    auto back_item = []() -> ScanItem {
      return {QString::fromUtf8("↩ 返回模块选择"), nullptr, nullptr, true};
    };

    // 1. 送杯到嘴边模块
    {
      ScanGroup g;
      g.id = "mouth";
      g.label = QString::fromUtf8("🥤 送杯到嘴边");
      g.boxes = {mouth_box_};
      g.items.push_back({QString::fromUtf8("送杯到嘴边"), [this]() {
        if (stop_only_ && set_params_client_ && set_params_client_->service_is_ready()) {
          apply_mouth_params([this]() { send(serve_mouth_client_); });
        } else {
          send(serve_mouth_client_);
        }
      }, serve_mouth_, false});
      if (locate_head_client_ && locate_head_client_->service_is_ready()) {
        g.items.push_back({QString::fromUtf8("腕部识别头部"), [this]() {
          send(locate_head_client_);
        }, locate_head_, false});
      }
      g.items.push_back(back_item());
      groups.push_back(std::move(g));
    }

    // 2. 水杯移动模块
    {
      ScanGroup g;
      g.id = "move";
      g.label = QString::fromUtf8("🧭 水杯移动");
      g.boxes = {move_box_};
      g.items.push_back({QString::fromUtf8("↑ 向前（推远）"), [this]() { start_move(move_fwd_client_); }, move_fwd_, false});
      g.items.push_back({QString::fromUtf8("↓ 向后（拉近）"), [this]() { start_move(move_bwd_client_); }, move_bwd_, false});
      g.items.push_back({QString::fromUtf8("← 向左移"), [this]() { start_move(move_left_client_); }, move_left_, false});
      g.items.push_back({QString::fromUtf8("→ 向右移"), [this]() { start_move(move_right_client_); }, move_right_, false});
      g.items.push_back({QString::fromUtf8("移至绿点目标"), [this]() { start_move(move_target_client_); }, move_target_, false});
      g.items.push_back(back_item());
      groups.push_back(std::move(g));
    }

    // 3. 自动倒水模块
    {
      ScanGroup g;
      g.id = "pour";
      g.label = QString::fromUtf8("💧 自动倒水");
      g.boxes = {pour_box_};
      g.items.push_back({QString::fromUtf8("A → B 倒水"), [this]() { start_pour(pour_ab_client_); }, pour_ab_, false});
      g.items.push_back({QString::fromUtf8("B → A 倒水"), [this]() { start_pour(pour_ba_client_); }, pour_ba_, false});
      g.items.push_back(back_item());
      groups.push_back(std::move(g));
    }

    // 4. 夹杯与归位模块
    {
      ScanGroup g;
      g.id = "cup_ops";
      g.label = QString::fromUtf8("📦 夹杯与归位");
      g.group_buttons = {run_, return_};
      g.items.push_back({QString::fromUtf8("一键夹杯到托盘"), [this]() { start_transfer(); }, run_, false});
      g.items.push_back({QString::fromUtf8("机械臂归位"), [this]() { send(return_client_); }, return_, false});
      g.items.push_back(back_item());
      groups.push_back(std::move(g));
    }

    // 4. 语音与视觉控制模块（仅在对应节点在线时出现）
    {
      ScanGroup g;
      g.id = "assistive";
      g.label = QString::fromUtf8("🎙 语音与视觉");
      if (voice_box_->isVisible()) g.boxes.push_back(voice_box_);
      if (vision_box_->isVisible()) g.boxes.push_back(vision_box_);
      if (voice_box_->isVisible() && voice_listen_->isEnabled()) {
        g.items.push_back({QString::fromUtf8("按一下说话"), [this]() {
          if (!pending_) send(voice_listen_client_);
        }, voice_listen_, false});
      }
      if (voice_box_->isVisible() && voice_cont_->isEnabled()) {
        g.items.push_back({
          voice_continuous_ ? QString::fromUtf8("停止持续监听") : QString::fromUtf8("持续免手监听"),
          [this]() { if (!pending_) send(voice_cont_client_); },
          voice_cont_, false
        });
      }
      if (vision_box_->isVisible() && vision_gesture_->isEnabled()) {
        g.items.push_back({
          vision_gesture_on_ ? QString::fromUtf8("关闭手势控制") : QString::fromUtf8("开启手势控制"),
          [this]() { if (!pending_) send(vision_gesture_client_); },
          vision_gesture_, false
        });
      }
      if (vision_box_->isVisible() && vision_face_->isEnabled()) {
        g.items.push_back({
          vision_face_on_ ? QString::fromUtf8("关闭面部控制") : QString::fromUtf8("开启面部控制"),
          [this]() { if (!pending_) send(vision_face_client_); },
          vision_face_, false
        });
      }
      if (!g.items.empty()) {
        g.items.push_back(back_item());
        groups.push_back(std::move(g));
      }
    }

    // 5. 仿真场景模块（仅在仿真模式可见时出现）
    if (scene_box_->isVisible()) {
      ScanGroup g;
      g.id = "scene";
      g.label = QString::fromUtf8("🎲 仿真场景");
      g.boxes = {scene_box_};
      if (random_scene_->isEnabled()) {
        g.items.push_back({QString::fromUtf8("随机摆放"), [this]() {
          if (!pending_) send(random_scene_client_);
        }, random_scene_, false});
      }
      if (reset_scene_->isEnabled()) {
        g.items.push_back({QString::fromUtf8("默认位置"), [this]() {
          reset_scene_->click();
        }, reset_scene_, false});
      }
      if (!g.items.empty()) {
        g.items.push_back(back_item());
        groups.push_back(std::move(g));
      }
    }

    return groups;
  }

  void advance_scan() {
    if (!scan_enabled_) return;
    const auto now = std::chrono::steady_clock::now();
    const bool fresh = now - last_state_ <= std::chrono::seconds(2);
    const auto ctx = current_scan_context(fresh);
    if (ctx == ScanContext::HoldingAtMouth) {
      const auto items = build_holding_scan_items();
      if (!items.empty()) {
        scan_item_index_ = (scan_item_index_ + 1) % static_cast<int>(items.size());
      }
    } else if (ctx == ScanContext::Idle) {
      const auto groups = build_scan_groups();
      if (groups.empty()) {
        reset_scan_hierarchy();
      } else if (scan_level_ == ScanLevel::Groups) {
        scan_group_index_ = (scan_group_index_ + 1) % static_cast<int>(groups.size());
      } else {
        const int g_idx = find_scan_group_index(groups, scan_active_group_id_);
        if (g_idx < 0 || groups[g_idx].items.empty()) {
          reset_scan_hierarchy();
        } else {
          const int n = static_cast<int>(groups[g_idx].items.size());
          const int next = (scan_item_index_ + 1) % n;
          if (next == 0) {
            ++scan_inner_cycles_;
            if (scan_inner_cycles_ >= kScanMaxInnerCycles) {
              exit_scan_group(groups, QString::fromUtf8("↩ 两轮未选，已自动返回大模块扫描"), now);
              update_scan_ui(fresh);
              return;
            }
          }
          scan_item_index_ = next;
        }
      }
    }
    update_scan_ui(fresh);
  }

  void trigger_scan_action() {
    if (!scan_enabled_) return;
    const auto now = std::chrono::steady_clock::now();
    const bool fresh = now - last_state_ <= std::chrono::seconds(2);
    const auto ctx = current_scan_context(fresh);

    // Emergency stop while moving has zero debounce.
    if (ctx == ScanContext::Moving) {
      if (stop_client_ && stop_client_->service_is_ready()) {
        scan_flash_until_ = now + std::chrono::milliseconds(500);
        scan_flash_text_ = QString::fromUtf8("已触发急停（空格）");
        send(stop_client_);
        update_scan_ui(fresh);
      }
      return;
    }

    if (now - scan_last_trigger_ < std::chrono::milliseconds(400)) return;
    scan_last_trigger_ = now;

    if (ctx == ScanContext::Locked) {
      if (!pending_ && release_client_ && release_client_->service_is_ready()) {
        scan_flash_until_ = now + std::chrono::milliseconds(500);
        scan_flash_text_ = QString::fromUtf8("已触发解除锁止（空格）");
        send(release_client_);
        update_scan_ui(fresh);
      }
      return;
    }

    if (ctx == ScanContext::HoldingAtMouth) {
      const auto items = build_holding_scan_items();
      if (items.empty()) return;
      const int idx = std::max(0, std::min(scan_item_index_, static_cast<int>(items.size()) - 1));
      scan_flash_until_ = now + std::chrono::milliseconds(500);
      scan_flash_text_ = QString::fromUtf8("✓ 已触发：%1").arg(items[idx].label);
      scan_flash_item_ = true;
      if (items[idx].invoke) items[idx].invoke();
      scan_timer_->start(scan_interval_ms_);
      update_scan_ui(fresh);
      return;
    }

    if (ctx != ScanContext::Idle) return;
    const auto groups = build_scan_groups();
    if (groups.empty()) return;

    // Level 1: Select a big module and enter Level 2 scanning inside it.
    if (scan_level_ == ScanLevel::Groups) {
      const int g_idx = std::max(0, std::min(scan_group_index_, static_cast<int>(groups.size()) - 1));
      scan_level_ = ScanLevel::Items;
      scan_group_index_ = g_idx;
      scan_active_group_id_ = groups[g_idx].id;
      scan_item_index_ = 0;
      scan_inner_cycles_ = 0;
      scan_flash_until_ = now + std::chrono::milliseconds(380);
      scan_flash_text_ = QString::fromUtf8("✓ 已进入模块：%1").arg(groups[g_idx].label);
      scan_flash_item_ = false;
      scan_timer_->start(scan_interval_ms_);
      update_scan_ui(fresh);
      return;
    }

    // Level 2: Trigger highlighted item inside the selected module, or return to Level 1.
    const int g_idx = find_scan_group_index(groups, scan_active_group_id_);
    if (g_idx < 0 || groups[g_idx].items.empty()) {
      reset_scan_hierarchy();
      update_scan_ui(fresh);
      return;
    }
    const auto &items = groups[g_idx].items;
    const int idx = std::max(0, std::min(scan_item_index_, static_cast<int>(items.size()) - 1));
    if (items[idx].is_back) {
      exit_scan_group(groups, QString::fromUtf8("↩ 已返回大模块扫描"), now);
      update_scan_ui(fresh);
      return;
    }
    scan_inner_cycles_ = 0;
    scan_flash_until_ = now + std::chrono::milliseconds(500);
    scan_flash_text_ = QString::fromUtf8("✓ 已执行：%1").arg(items[idx].label);
    scan_flash_item_ = true;
    if (items[idx].invoke) items[idx].invoke();
    scan_timer_->start(scan_interval_ms_);
    update_scan_ui(fresh);
  }

  void update_scan_ui(bool fresh) {
    if (!scan_enabled_) return;
    const auto now = std::chrono::steady_clock::now();
    const auto ctx = current_scan_context(fresh);
    if (ctx != scan_last_context_) {
      scan_last_context_ = ctx;
      reset_scan_hierarchy();
      scan_timer_->start(scan_interval_ms_);
    }
    const bool flashing = now < scan_flash_until_;

    if (ctx == ScanContext::Moving) {
      scan_items_widget_->hide();
      clear_scan_highlights();
      scan_banner_->setText(flashing
        ? scan_flash_text_
        : QString::fromUtf8("⚠ 机械臂运动中 · 按【空格键】立即急停"));
      scan_banner_->setStyleSheet(
        "background:#c62828;color:white;border:2px solid #8e0000;"
        "border-radius:4px;padding:8px;font-weight:bold;font-size:12px;");
      return;
    }
    if (ctx == ScanContext::Locked) {
      scan_items_widget_->hide();
      clear_scan_highlights();
      scan_banner_->setText(flashing
        ? scan_flash_text_
        : QString::fromUtf8("🔒 已急停锁止 · 按【空格键】解除软件锁止"));
      scan_banner_->setStyleSheet(
        "background:#e65100;color:white;border:2px solid #bf360c;"
        "border-radius:4px;padding:8px;font-weight:bold;font-size:12px;");
      return;
    }
    if (ctx == ScanContext::Offline) {
      scan_items_widget_->hide();
      clear_scan_highlights();
      scan_banner_->setText(QString::fromUtf8("等待机械臂空闲就绪（真机模式请确认电机已使能）"));
      scan_banner_->setStyleSheet(
        "background:#eceff1;color:#455a64;border:1px solid #b0bec5;"
        "border-radius:4px;padding:6px;font-weight:bold;font-size:11px;");
      return;
    }

    if (ctx == ScanContext::HoldingAtMouth) {
      const auto items = build_holding_scan_items();
      if (items.empty()) {
        scan_items_widget_->hide();
        clear_scan_highlights();
        return;
      }
      if (scan_item_index_ >= static_cast<int>(items.size())) scan_item_index_ = 0;
      const auto &cur = items[scan_item_index_];
      if (flashing) {
        scan_banner_->setText(scan_flash_text_);
        scan_banner_->setStyleSheet(
          "background:#2e7d32;color:white;border:2px solid #1b5e20;"
          "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
      } else {
        scan_banner_->setText(QString::fromUtf8("🥤 嘴边持杯中 · 当前：%1（按空格执行）").arg(cur.label));
        scan_banner_->setStyleSheet(
          "background:#e3f2fd;color:#0d47a1;border:1px solid #64b5f6;"
          "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
      }
      apply_scan_highlights({mouth_box_}, true, {}, cur.button, false, flashing);
      scan_items_widget_->show();
      for (int i = 0; i < static_cast<int>(scan_tiles_.size()); ++i) {
        auto *tile = scan_tiles_[i];
        if (i < static_cast<int>(items.size())) {
          const bool active = (i == scan_item_index_);
          tile->setText(active ? QString::fromUtf8("▶ %1").arg(items[i].label) : items[i].label);
          if (active) {
            tile->setStyleSheet(flashing
              ? "background:#2e7d32;color:white;border:2px solid #1b5e20;border-radius:4px;font-weight:bold;padding:3px;"
              : "background:#ef6c00;color:white;border:2px solid #bf360c;border-radius:4px;font-weight:bold;padding:3px;");
          } else {
            tile->setStyleSheet(
              "background:#f3f4f6;color:#374151;border:1px solid #d1d5db;border-radius:4px;padding:3px;");
          }
          tile->show();
        } else {
          tile->hide();
        }
      }
      return;
    }

    // Idle: Two-level hierarchical scanning (Groups -> Items inside selected group)
    const auto groups = build_scan_groups();
    if (groups.empty()) {
      scan_items_widget_->hide();
      clear_scan_highlights();
      return;
    }

    if (scan_level_ == ScanLevel::Groups) {
      if (scan_group_index_ >= static_cast<int>(groups.size())) scan_group_index_ = 0;
      const auto &cur_group = groups[scan_group_index_];
      if (flashing) {
        scan_banner_->setText(scan_flash_text_);
        scan_banner_->setStyleSheet(
          "background:#2e7d32;color:white;border:2px solid #1b5e20;"
          "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
      } else {
        scan_banner_->setText(
          QString::fromUtf8("【1/2 大模块扫描】当前：%1 · 按【空格键】进入").arg(cur_group.label));
        scan_banner_->setStyleSheet(
          "background:#fff8e1;color:#e65100;border:2px solid #ffb300;"
          "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
      }
      apply_scan_highlights(cur_group.boxes, false, cur_group.group_buttons, nullptr, false, flashing);

      scan_items_widget_->show();
      for (int i = 0; i < static_cast<int>(scan_tiles_.size()); ++i) {
        auto *tile = scan_tiles_[i];
        if (i < static_cast<int>(groups.size())) {
          const bool active = (i == scan_group_index_);
          int action_count = 0;
          for (const auto &it : groups[i].items) {
            if (!it.is_back) ++action_count;
          }
          const QString caption = QString::fromUtf8("%1 (%2项)").arg(groups[i].label).arg(action_count);
          tile->setText(active ? QString::fromUtf8("▶ %1").arg(caption) : caption);
          if (active) {
            tile->setStyleSheet(flashing
              ? "background:#2e7d32;color:white;border:2px solid #1b5e20;border-radius:4px;font-weight:bold;padding:4px;"
              : "background:#ef6c00;color:white;border:2px solid #bf360c;border-radius:4px;font-weight:bold;padding:4px;");
          } else {
            tile->setStyleSheet(
              "background:#fffaf0;color:#4e342e;border:1px solid #ffcc80;border-radius:4px;font-weight:bold;padding:4px;");
          }
          tile->show();
        } else {
          tile->hide();
        }
      }
      return;
    }

    // Level 2: Scanning items inside the selected module
    int g_idx = find_scan_group_index(groups, scan_active_group_id_);
    if (g_idx < 0 || groups[g_idx].items.empty()) {
      reset_scan_hierarchy();
      update_scan_ui(fresh);
      return;
    }
    scan_group_index_ = g_idx;
    const auto &group = groups[g_idx];
    const auto &items = group.items;
    if (scan_item_index_ >= static_cast<int>(items.size())) scan_item_index_ = 0;
    const auto &cur = items[scan_item_index_];

    if (flashing) {
      scan_banner_->setText(scan_flash_text_);
      scan_banner_->setStyleSheet(
        "background:#2e7d32;color:white;border:2px solid #1b5e20;"
        "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
    } else if (cur.is_back) {
      scan_banner_->setText(
        QString::fromUtf8("【2/2 %1】当前：%2 · 按【空格键】返回上级").arg(group.label, cur.label));
      scan_banner_->setStyleSheet(
        "background:#fff3e0;color:#bf360c;border:2px solid #fb8c00;"
        "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
    } else {
      scan_banner_->setText(
        QString::fromUtf8("【2/2 %1】当前：%2 · 按【空格键】执行").arg(group.label, cur.label));
      scan_banner_->setStyleSheet(
        "background:#e3f2fd;color:#0d47a1;border:2px solid #1976d2;"
        "border-radius:4px;padding:5px;font-weight:bold;font-size:11px;");
    }
    const bool item_flash = flashing && scan_flash_item_;
    apply_scan_highlights(group.boxes, true, group.group_buttons, cur.button, true, item_flash);

    scan_items_widget_->show();
    for (int i = 0; i < static_cast<int>(scan_tiles_.size()); ++i) {
      auto *tile = scan_tiles_[i];
      if (i < static_cast<int>(items.size())) {
        const bool active = (i == scan_item_index_);
        tile->setText(active ? QString::fromUtf8("▶ %1").arg(items[i].label) : items[i].label);
        if (active) {
          if (item_flash) {
            tile->setStyleSheet(
              "background:#2e7d32;color:white;border:2px solid #1b5e20;border-radius:4px;font-weight:bold;padding:3px;");
          } else if (items[i].is_back) {
            tile->setStyleSheet(
              "background:#f57c00;color:white;border:2px solid #bf360c;border-radius:4px;font-weight:bold;padding:3px;");
          } else {
            tile->setStyleSheet(
              "background:#1565c0;color:white;border:2px solid #0d47a1;border-radius:4px;font-weight:bold;padding:3px;");
          }
        } else if (items[i].is_back) {
          tile->setStyleSheet(
            "background:#fff3e0;color:#bf360c;border:1px dashed #fb8c00;border-radius:4px;font-weight:bold;padding:3px;");
        } else {
          tile->setStyleSheet(
            "background:#f3f4f6;color:#374151;border:1px solid #d1d5db;border-radius:4px;padding:3px;");
        }
        tile->show();
      } else {
        tile->hide();
      }
    }
  }

  void update_strategy_hint() {
    const bool is_auto = pitch_mode_->currentIndex() == 0;
    if (is_auto && !has_recommended_) {
      strategy_hint_->setText(QString::fromUtf8("策略：≤35° 水平侧推，>35° 斜上垂直下插"));
      return;
    }
    const double angle = is_auto ? recommended_pitch_ : pitch_spin_->value();
    const QString strat = angle <= 35.0
      ? QString::fromUtf8("水平侧推（杯后退让推入）")
      : QString::fromUtf8("斜上垂直下插（适合近距）");
    strategy_hint_->setText(
      QString::fromUtf8("本次执行：%1° · %2").arg(QString::number(angle, 'f', 0), strat));
  }

  std::shared_ptr<SetParameters::Request> make_param_request() const {
    auto req = std::make_shared<SetParameters::Request>();
    auto add_double = [&](const std::string &name, double value) {
      rcl_interfaces::msg::Parameter p;
      p.name = name;
      p.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE;
      p.value.double_value = value;
      req->parameters.push_back(p);
    };
    add_double("grasp_pitch_deg", pitch_mode_->currentIndex() == 0 ? 0.0 : pitch_spin_->value());
    add_double("grasp_radial_offset_m", grasp_radial_spin_->value() / 1000.0);
    add_double("grasp_z_offset_m", grasp_z_spin_->value() / 1000.0);
    add_double("place_z_offset_m", place_z_spin_->value() / 1000.0);
    add_double("grasp_close_margin_m", grasp_close_spin_->value() / 1000.0);
    add_double("motion_speed_scale", speed_spin_->value() / 100.0);
    return req;
  }

  void apply_grasp_params(std::function<void()> on_applied = nullptr) {
    if (!stop_only_ || !set_params_client_ || !set_params_client_->service_is_ready()) {
      if (on_applied) on_applied();
      return;
    }
    auto req = make_param_request();
    set_params_client_->async_send_request(req,
      [this, cb = std::move(on_applied)](ParamClient::SharedFuture future) {
        try {
          auto resp = future.get();
          for (const auto &r : resp->results) {
            if (!r.successful) {
              const QString reason = QString::fromStdString(r.reason);
              result_->setText(QString::fromUtf8("参数设置失败：") + reason);
              local_error_ = true;
              local_error_text_ = QString::fromUtf8("出错原因：参数设置失败 - ") + reason;
              refresh_error_banner(false);
              return;
            }
          }
          if (cb) cb();
        } catch (const std::exception &e) {
          result_->setText(QString::fromUtf8("参数同步异常：") + e.what());
        }
      });
  }

  void apply_scene_positions() {
    if (!stop_only_ || hardware_ || !set_params_client_ || !set_params_client_->service_is_ready()) return;
    auto req = std::make_shared<SetParameters::Request>();
    auto add_double = [&](const std::string &name, double value) {
      rcl_interfaces::msg::Parameter p;
      p.name = name;
      p.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE;
      p.value.double_value = value;
      req->parameters.push_back(p);
    };
    add_double("cup_x", cup_x_spin_->value() / 100.0);
    add_double("cup_y", cup_y_spin_->value() / 100.0);
    add_double("tray_x", tray_x_spin_->value() / 100.0);
    add_double("tray_y", tray_y_spin_->value() / 100.0);
    set_params_client_->async_send_request(req,
      [this](ParamClient::SharedFuture future) {
        try {
          auto resp = future.get();
          for (const auto &r : resp->results) {
            if (!r.successful) {
              const QString reason = QString::fromStdString(r.reason);
              result_->setText(QString::fromUtf8("位置无效：") + reason);
              return;
            }
          }
          local_error_ = false;
          result_->setText(QString::fromUtf8("已更新仿真杯子与托盘位置"));
        } catch (const std::exception &e) {
          result_->setText(QString::fromUtf8("位置同步异常：") + e.what());
        }
      });
  }

  void apply_move_params(std::function<void()> on_applied = nullptr) {
    if (!stop_only_ || !set_params_client_ || !set_params_client_->service_is_ready()) {
      if (on_applied) on_applied();
      return;
    }
    auto req = make_param_request();
    auto add_double = [&](const std::string &name, double value) {
      rcl_interfaces::msg::Parameter p;
      p.name = name;
      p.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE;
      p.value.double_value = value;
      req->parameters.push_back(p);
    };
    add_double("move_step_m", move_step_spin_->value() / 100.0);
    add_double("target_x", target_x_spin_->value() / 100.0);
    add_double("target_y", target_y_spin_->value() / 100.0);
    set_params_client_->async_send_request(req,
      [this, cb = std::move(on_applied)](ParamClient::SharedFuture future) {
        try {
          auto resp = future.get();
          for (const auto &r : resp->results) {
            if (!r.successful) {
              const QString reason = QString::fromStdString(r.reason);
              result_->setText(QString::fromUtf8("目标设置无效：") + reason);
              return;
            }
          }
          if (cb) cb();
        } catch (const std::exception &e) {
          result_->setText(QString::fromUtf8("目标同步异常：") + e.what());
        }
      });
  }

  void apply_mouth_params(std::function<void()> on_applied = nullptr) {
    if (!stop_only_ || !set_params_client_ || !set_params_client_->service_is_ready()) {
      if (on_applied) on_applied();
      return;
    }
    auto req = make_param_request();
    auto add_double = [&](const std::string &name, double value) {
      rcl_interfaces::msg::Parameter p;
      p.name = name;
      p.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE;
      p.value.double_value = value;
      req->parameters.push_back(p);
    };
    add_double("mouth_x", mouth_x_spin_->value() / 100.0);
    add_double("mouth_y", mouth_y_spin_->value() / 100.0);
    add_double("mouth_z", mouth_z_spin_->value() / 100.0);
    add_double("mouth_safety_distance_m", mouth_dist_spin_->value() / 100.0);
    set_params_client_->async_send_request(req,
      [this, cb = std::move(on_applied)](ParamClient::SharedFuture future) {
        try {
          auto resp = future.get();
          for (const auto &r : resp->results) {
            if (!r.successful) {
              const QString reason = QString::fromStdString(r.reason);
              result_->setText(QString::fromUtf8("嘴部参数无效：") + reason);
              return;
            }
          }
          if (cb) cb();
        } catch (const std::exception &e) {
          result_->setText(QString::fromUtf8("嘴部参数同步异常：") + e.what());
        }
      });
  }

  void apply_auto_locate_head(bool enabled) {
    if (!stop_only_ || !set_params_client_ || !set_params_client_->service_is_ready()) return;
    auto req = make_param_request();
    rcl_interfaces::msg::Parameter p;
    p.name = "auto_locate_head_before_serve";
    p.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_BOOL;
    p.value.bool_value = enabled;
    req->parameters.push_back(p);
    set_params_client_->async_send_request(req);
  }

  void start_move(Client::SharedPtr client) {
    if (!client) return;
    if (stop_only_ && set_params_client_ && set_params_client_->service_is_ready()) {
      apply_move_params([this, client]() { send(client); });
    } else {
      send(client);
    }
  }

  void apply_pour_params(std::function<void()> on_applied = nullptr) {
    if (!stop_only_ || !set_params_client_ || !set_params_client_->service_is_ready()) {
      if (on_applied) on_applied();
      return;
    }
    auto req = make_param_request();
    auto add_double = [&](const std::string &name, double value) {
      rcl_interfaces::msg::Parameter p;
      p.name = name;
      p.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE;
      p.value.double_value = value;
      req->parameters.push_back(p);
    };
    add_double("pour_tilt_deg", pour_tilt_spin_->value());
    add_double("pour_radial_offset_m", pour_radial_spin_->value() / 1000.0);
    set_params_client_->async_send_request(req,
      [this, cb = std::move(on_applied)](ParamClient::SharedFuture future) {
        try {
          auto resp = future.get();
          for (const auto &r : resp->results) {
            if (!r.successful) {
              const QString reason = QString::fromStdString(r.reason);
              result_->setText(QString::fromUtf8("倒水参数无效：") + reason);
              local_error_ = true;
              local_error_text_ = QString::fromUtf8("出错原因：倒水参数无效 - ") + reason;
              refresh_error_banner(false);
              return;
            }
          }
          if (cb) cb();
        } catch (const std::exception &e) {
          result_->setText(QString::fromUtf8("倒水参数同步异常：") + e.what());
        }
      });
  }

  void start_pour(Client::SharedPtr client) {
    if (!client) return;
    if (stop_only_ && set_params_client_ && set_params_client_->service_is_ready()) {
      apply_pour_params([this, client]() { send(client); });
    } else {
      send(client);
    }
  }

  void start_transfer() {
    if (stop_only_ && set_params_client_ && set_params_client_->service_is_ready()) {
      apply_grasp_params([this]() { send(run_client_); });
    } else {
      send(run_client_);
    }
  }

  void send_llm_prompt() {
    if (!llm_prompt_pub_ || !llm_ready_) return;
    const QString text = llm_input_->text().trimmed();
    if (text.isEmpty()) return;
    QJsonObject payload;
    payload.insert("prompt", text);
    payload.insert("auto_confirm", true);
    std_msgs::msg::String msg;
    msg.data = QJsonDocument(payload).toJson(QJsonDocument::Compact).toStdString();
    llm_prompt_pub_->publish(msg);
    llm_input_->clear();
    llm_status_label_->setStyleSheet("color:#1565c0;font-weight:bold;font-size:11px;");
    llm_status_label_->setText(QString::fromUtf8("正在规划并执行：「%1」…").arg(text));
  }

  void handle_llm_json(const std::string &payload) {
    const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(payload));
    if (!doc.isObject()) return;
    const auto obj = doc.object();
    llm_state_seen_ = true;
    llm_ready_ = obj.value("ready").toBool();
    llm_busy_ = obj.value("busy").toBool();
    const QString model = obj.value("model").toString();
    const QString status_msg = obj.value("status_message").toString();
    const QString last_prompt = obj.value("last_prompt").toString();
    const QString last_reply = obj.value("last_reply").toString();
    const double latency_ms = obj.value("last_latency_ms").toDouble(0.0);
    const auto exec_arr = obj.value("last_execution").toArray();

    QStringList lines;
    if (!model.isEmpty()) {
      QString header = QString::fromUtf8("模型：%1").arg(model);
      if (latency_ms > 0.0) {
        header += QString::fromUtf8("（%1 ms）").arg(static_cast<int>(std::round(latency_ms)));
      }
      lines.append(header);
    }
    if (!status_msg.isEmpty()) {
      lines.append(status_msg);
    }
    if (!exec_arr.isEmpty()) {
      for (int i = 0; i < exec_arr.size(); ++i) {
        const auto item = exec_arr.at(i).toObject();
        const bool ok = item.value("ok").toBool();
        lines.append(QString::fromUtf8("  %1 %2：%3")
          .arg(ok ? QString::fromUtf8("✓") : QString::fromUtf8("✗"))
          .arg(item.value("label_zh").toString())
          .arg(item.value("message").toString()));
      }
    } else if (!last_reply.isEmpty() && last_reply != status_msg) {
      lines.append(QString::fromUtf8("回复：%1").arg(last_reply));
    }
    if (!last_prompt.isEmpty() && exec_arr.isEmpty() && lines.size() <= 2) {
      lines.append(QString::fromUtf8("指令：「%1」").arg(last_prompt));
    }

    if (!llm_ready_) {
      llm_status_label_->setStyleSheet("color:#b71c1c;font-weight:bold;font-size:11px;");
    } else if (llm_busy_) {
      llm_status_label_->setStyleSheet("color:#6a1b9a;font-weight:bold;font-size:11px;");
    } else {
      llm_status_label_->setStyleSheet("color:#1565c0;font-weight:bold;font-size:11px;");
    }
    llm_status_label_->setText(lines.join("\n"));
  }

  void handle_voice_json(const std::string &payload) {
    const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(payload));
    if (!doc.isObject()) return;
    const auto obj = doc.object();
    voice_model_ready_ = obj.value("model_ready").toBool();
    voice_continuous_ = obj.value("continuous").toBool();
    voice_llm_listening_ = obj.value("llm_listening").toBool();
    const bool route_to_llm = obj.value("route_to_llm").toBool();
    if (route_to_llm) {
      voice_box_->setTitle(QString::fromUtf8("离线语音控制（Whisper → 本地大模型）"));
    }
    const QString mode = obj.value("mode").toString();
    const QString transcript = obj.value("last_transcript").toString();
    const QString action = obj.value("last_action").toString();
    const QString res = obj.value("last_result").toString();
    QString line = QString::fromUtf8("状态：") + res;
    if (!transcript.isEmpty()) {
      line = QString::fromUtf8("识别：\"%1\"").arg(transcript);
      if (!action.isEmpty()) line += QString::fromUtf8(" → %1").arg(action);
      if (!res.isEmpty()) line += QString::fromUtf8("\n%1").arg(res);
    }
    if (mode == "listening" || mode == "listening_llm") {
      voice_status_label_->setStyleSheet("color:#c62828;font-weight:bold;font-size:11px;");
    } else if (voice_continuous_) {
      voice_status_label_->setStyleSheet("color:#2e7d32;font-weight:bold;font-size:11px;");
    } else {
      voice_status_label_->setStyleSheet("color:#4a148c;font-weight:bold;font-size:11px;");
    }
    voice_status_label_->setText(line);
  }

  void handle_vision_json(const std::string &payload) {
    const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(payload));
    if (!doc.isObject()) return;
    const auto obj = doc.object();
    vision_gesture_on_ = obj.value("gesture_enabled").toBool();
    vision_face_on_ = obj.value("face_enabled").toBool();
    const QString cur_g_zh = obj.value("current_gesture_zh").toString();
    const double g_prog = obj.value("gesture_progress").toDouble();
    const QString face_hint = obj.value("face_hint").toString();
    const QString last_act = obj.value("last_action").toString();
    const QString res = obj.value("last_result").toString();
    const QString err = obj.value("error").toString();

    QString line;
    if (!err.isEmpty()) {
      line = err;
      vision_status_label_->setStyleSheet("color:#c62828;font-weight:bold;font-size:11px;");
    } else if (vision_gesture_on_ || vision_face_on_) {
      QString live;
      if (vision_gesture_on_ && !cur_g_zh.isEmpty()) {
        live = QString::fromUtf8("手势：%1 (%2%)").arg(cur_g_zh).arg(static_cast<int>(std::round(g_prog * 100.0)));
      } else if (vision_face_on_ && !face_hint.isEmpty()) {
        live = QString::fromUtf8("面部：%1").arg(face_hint);
      } else {
        live = QString::fromUtf8("前置相机识别中");
      }
      line = live;
      if (!last_act.isEmpty() || !res.isEmpty()) {
        line += QString::fromUtf8("\n%1").arg(res.isEmpty() ? last_act : res);
      }
      vision_status_label_->setStyleSheet("color:#2e7d32;font-weight:bold;font-size:11px;");
    } else {
      line = res.isEmpty() ? QString::fromUtf8("视觉控制待机中") : res;
      vision_status_label_->setStyleSheet("color:#00695c;font-weight:bold;font-size:11px;");
    }
    vision_status_label_->setText(line);
  }

  void sync_rviz_displays(bool hardware_mode, bool force_reset_scene) {
    auto *ctx = getDisplayContext();
    if (!ctx) return;
    auto *root = ctx->getRootDisplayGroup();
    if (!root) return;
    std::function<void(rviz_common::DisplayGroup *)> walk = [&](rviz_common::DisplayGroup *group) {
      if (!group) return;
      for (int i = 0; i < group->numDisplays(); ++i) {
        if (auto *sub = group->getGroupAt(i)) {
          walk(sub);
          continue;
        }
        auto *disp = group->getDisplayAt(i);
        if (!disp) continue;
        const QString name = disp->getName();
        const QString cls = disp->getClassId();
        if (cls == "rviz_default_plugins/RobotModel" && name.contains("Real arm")) {
          if (hardware_mode) {
            if (disp->isEnabled()) {
              disp->reset();
            } else {
              disp->setEnabled(true);
            }
          } else {
            disp->reset();
            disp->setEnabled(false);
          }
        } else if (force_reset_scene &&
                   (cls == "rviz_default_plugins/InteractiveMarkers" ||
                    cls == "rviz_default_plugins/MarkerArray")) {
          if (disp->isEnabled()) {
            disp->reset();
          }
        }
      }
    };
    walk(root);
  }

  void handle_mode_state_json(const std::string &payload) {
    const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(payload));
    if (!doc.isObject()) return;
    const auto obj = doc.object();
    const bool switching = obj.value("switching").toBool(false);
    const QString msg = obj.value("message").toString().trimmed();
    if (switching) {
      mode_switching_ = true;
      mode_switch_text_ = msg.isEmpty() ? QString::fromUtf8("正在切换运行模式，请稍候…") : msg;
      mode_switch_deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(25);
      params_synced_ = false;
      has_recommended_ = false;
      scene_editable_ = false;
      holding_at_mouth_ = false;
      voice_model_ready_ = false;
      voice_continuous_ = false;
      voice_llm_listening_ = false;
      llm_state_seen_ = false;
      llm_ready_ = false;
      llm_busy_ = false;
      vision_gesture_on_ = false;
      vision_face_on_ = false;
      local_error_ = false;
      local_error_text_.clear();
      backend_error_reason_.clear();
      error_box_->clear();
      error_box_->hide();
      state_->setText(mode_switch_text_);
    } else if (mode_switching_) {
      const auto cap = std::chrono::steady_clock::now() + std::chrono::seconds(15);
      if (cap < mode_switch_deadline_) mode_switch_deadline_ = cap;
    }
  }

  void handle_status_json(const std::string &payload) {
    const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(payload));
    if (!doc.isObject()) return;
    const auto obj = doc.object();
    const QString session_id = obj.value("session_id").toString();
    const bool has_hw_flag = obj.contains("hardware_mode");
    const bool hw_flag = has_hw_flag ? obj.value("hardware_mode").toBool(false) : hardware_;
    if (!session_id.isEmpty() && session_id != last_session_id_) {
      const bool is_restart = !last_session_id_.isEmpty();
      last_session_id_ = session_id;
      if (has_hw_flag) {
        hardware_ = stop_only_ && hw_flag;
        power_controls_->setVisible(hardware_);
      }
      if (is_restart || mode_switching_) {
        mode_switching_ = false;
        params_synced_ = false;
        has_recommended_ = false;
        local_error_ = false;
        local_error_text_.clear();
        backend_error_reason_.clear();
        error_box_->clear();
        error_box_->hide();
        result_->setText(hardware_
          ? QString::fromUtf8("已在当前窗口切换至真机模式")
          : QString::fromUtf8("已在当前窗口切换至仿真模式"));
        sync_rviz_displays(hardware_, true);
      } else {
        sync_rviz_displays(hardware_, false);
      }
    }
    if (mode_switching_) return;
    if (obj.contains("scene_editable")) {
      scene_editable_ = obj.value("scene_editable").toBool();
    }
    if (obj.value("cup_target_xy_m").isArray() && obj.value("tray_target_xy_m").isArray()) {
      const auto cup_arr = obj.value("cup_target_xy_m").toArray();
      const auto tray_arr = obj.value("tray_target_xy_m").toArray();
      if (cup_arr.size() == 2 && tray_arr.size() == 2) {
        auto sync_spin = [](QDoubleSpinBox *sp, double cm_val) {
          if (sp->hasFocus()) return;
          const double rounded = std::round(cm_val * 10.0) / 10.0;
          if (std::abs(sp->value() - rounded) > 0.05) {
            const QSignalBlocker blocker(sp);
            sp->setValue(rounded);
          }
        };
        sync_spin(cup_x_spin_, cup_arr.at(0).toDouble() * 100.0);
        sync_spin(cup_y_spin_, cup_arr.at(1).toDouble() * 100.0);
        sync_spin(tray_x_spin_, tray_arr.at(0).toDouble() * 100.0);
        sync_spin(tray_y_spin_, tray_arr.at(1).toDouble() * 100.0);
      }
    }
    if (obj.value("place_target_xy_m").isArray()) {
      const auto tgt_arr = obj.value("place_target_xy_m").toArray();
      if (tgt_arr.size() == 2) {
        auto sync_spin = [](QDoubleSpinBox *sp, double cm_val) {
          if (sp->hasFocus()) return;
          const double rounded = std::round(cm_val * 10.0) / 10.0;
          if (std::abs(sp->value() - rounded) > 0.05) {
            const QSignalBlocker blocker(sp);
            sp->setValue(rounded);
          }
        };
        sync_spin(target_x_spin_, tgt_arr.at(0).toDouble() * 100.0);
        sync_spin(target_y_spin_, tgt_arr.at(1).toDouble() * 100.0);
      }
    }
    if (obj.value("move_step_m").isDouble() && !move_step_spin_->hasFocus()) {
      const double step_cm = std::round(obj.value("move_step_m").toDouble() * 1000.0) / 10.0;
      if (std::abs(move_step_spin_->value() - step_cm) > 0.05) {
        const QSignalBlocker blocker(move_step_spin_);
        move_step_spin_->setValue(step_cm);
      }
    }
    if (obj.contains("holding_at_mouth")) {
      holding_at_mouth_ = obj.value("holding_at_mouth").toBool();
    }
    if (obj.value("mouth_xyz_m").isArray()) {
      const auto m_arr = obj.value("mouth_xyz_m").toArray();
      if (m_arr.size() == 3) {
        auto sync_spin = [](QDoubleSpinBox *sp, double cm_val) {
          if (sp->hasFocus()) return;
          const double rounded = std::round(cm_val * 10.0) / 10.0;
          if (std::abs(sp->value() - rounded) > 0.05) {
            const QSignalBlocker blocker(sp);
            sp->setValue(rounded);
          }
        };
        sync_spin(mouth_x_spin_, m_arr.at(0).toDouble() * 100.0);
        sync_spin(mouth_y_spin_, m_arr.at(1).toDouble() * 100.0);
        sync_spin(mouth_z_spin_, m_arr.at(2).toDouble() * 100.0);
      }
    }
    if (obj.value("mouth_safety_distance_m").isDouble() && !mouth_dist_spin_->hasFocus()) {
      const double dist_cm = std::round(obj.value("mouth_safety_distance_m").toDouble() * 1000.0) / 10.0;
      if (std::abs(mouth_dist_spin_->value() - dist_cm) > 0.05) {
        const QSignalBlocker blocker(mouth_dist_spin_);
        mouth_dist_spin_->setValue(dist_cm);
      }
    }
    if (obj.contains("auto_locate_head_before_serve")) {
      const bool auto_head = obj.value("auto_locate_head_before_serve").toBool(true);
      if (auto_locate_head_->isChecked() != auto_head) {
        const QSignalBlocker blocker(auto_locate_head_);
        auto_locate_head_->setChecked(auto_head);
      }
    }
    if (obj.contains("wrist_depth_available") || obj.contains("head_lock_source")) {
      const bool has_depth = obj.value("wrist_depth_available").toBool(false);
      const bool mouth_seen = obj.value("wrist_mouth_detected").toBool(false);
      const QString lock_src = obj.value("head_lock_source").toString("manual");
      if (lock_src == "wrist_rgbd" && obj.value("mouth_xyz_m").isArray()) {
        const auto m_arr = obj.value("mouth_xyz_m").toArray();
        const double age_s = obj.value("head_locked_age_sec").toDouble(0.0);
        head_track_status_->setStyleSheet("color:#2e7d32;font-size:11px;font-weight:bold;");
        head_track_status_->setText(QString::fromUtf8("腕部已锁定嘴部 (%1, %2, %3) cm（%4s 前）")
          .arg(m_arr.at(0).toDouble() * 100.0, 0, 'f', 1)
          .arg(m_arr.at(1).toDouble() * 100.0, 0, 'f', 1)
          .arg(m_arr.at(2).toDouble() * 100.0, 0, 'f', 1)
          .arg(age_s, 0, 'f', 0));
      } else if (has_depth && mouth_seen && obj.value("wrist_mouth_base_xyz_m").isArray()) {
        const auto live_arr = obj.value("wrist_mouth_base_xyz_m").toArray();
        head_track_status_->setStyleSheet("color:#1565c0;font-size:11px;font-weight:bold;");
        head_track_status_->setText(QString::fromUtf8("腕部实时检测到嘴部 (%1, %2, %3) cm")
          .arg(live_arr.at(0).toDouble() * 100.0, 0, 'f', 1)
          .arg(live_arr.at(1).toDouble() * 100.0, 0, 'f', 1)
          .arg(live_arr.at(2).toDouble() * 100.0, 0, 'f', 1));
      } else if (has_depth) {
        head_track_status_->setStyleSheet("color:#00695c;font-size:11px;font-weight:bold;");
        head_track_status_->setText(QString::fromUtf8("腕部 D435i 深度就绪 · 点击「腕部识别头部」扫描"));
      } else {
        head_track_status_->setStyleSheet("color:#555;font-size:11px;font-weight:bold;");
        head_track_status_->setText(QString::fromUtf8("头部定位：手动/假人坐标（双相机真机支持腕部 3D 识别）"));
      }
    }
    if (obj.value("pour_tilt_deg").isDouble() && !pour_tilt_spin_->hasFocus()) {
      const double tilt = std::round(obj.value("pour_tilt_deg").toDouble());
      if (std::abs(pour_tilt_spin_->value() - tilt) > 0.5) {
        const QSignalBlocker blocker(pour_tilt_spin_);
        pour_tilt_spin_->setValue(tilt);
      }
    }
    if (obj.value("pour_radial_offset_m").isDouble() && !pour_radial_spin_->hasFocus()) {
      const double radial_mm = std::round(obj.value("pour_radial_offset_m").toDouble() * 10000.0) / 10.0;
      if (std::abs(pour_radial_spin_->value() - radial_mm) > 0.05) {
        const QSignalBlocker blocker(pour_radial_spin_);
        pour_radial_spin_->setValue(radial_mm);
      }
    }
    if (obj.value("cup_pair").isObject()) {
      const auto pair = obj.value("cup_pair").toObject();
      const bool locked = pair.value("locked").toBool(false);
      const bool four_ready = pair.value("four_tag_ready").toBool(false);
      const bool ready = pair.value("ready").toBool(false);
      const int tags = pair.value("marker_count").toInt(0);
      const auto a_arr = pair.value("A_xy_m").toArray();
      const auto b_arr = pair.value("B_xy_m").toArray();
      if (locked && a_arr.size() == 2 && b_arr.size() == 2) {
        const QString dir = pair.value("direction").toString();
        pour_status_label_->setStyleSheet("color:#1565c0;font-size:11px;font-weight:bold;");
        pour_status_label_->setText(QString::fromUtf8("执行中（%1）· A (%2, %3) · B (%4, %5) cm")
          .arg(dir == "BA" ? QString::fromUtf8("B → A") : QString::fromUtf8("A → B"))
          .arg(a_arr.at(0).toDouble() * 100.0, 0, 'f', 1)
          .arg(a_arr.at(1).toDouble() * 100.0, 0, 'f', 1)
          .arg(b_arr.at(0).toDouble() * 100.0, 0, 'f', 1)
          .arg(b_arr.at(1).toDouble() * 100.0, 0, 'f', 1));
      } else if (four_ready && a_arr.size() == 2 && b_arr.size() == 2) {
        const double spread = pair.value("spread_mm").toDouble(0.0);
        pour_status_label_->setStyleSheet("color:#2e7d32;font-size:11px;font-weight:bold;");
        pour_status_label_->setText(QString::fromUtf8("双杯就绪（4 标记 · 波动 %1 mm）\nA (%2, %3) · B (%4, %5) cm")
          .arg(spread, 0, 'f', 1)
          .arg(a_arr.at(0).toDouble() * 100.0, 0, 'f', 1)
          .arg(a_arr.at(1).toDouble() * 100.0, 0, 'f', 1)
          .arg(b_arr.at(0).toDouble() * 100.0, 0, 'f', 1)
          .arg(b_arr.at(1).toDouble() * 100.0, 0, 'f', 1));
      } else if (ready) {
        pour_status_label_->setStyleSheet("color:#e65100;font-size:11px;font-weight:bold;");
        pour_status_label_->setText(QString::fromUtf8("双杯已识别（当前 %1 个标记，等待 4 标记稳定）").arg(tags));
      } else {
        const int cand = pair.value("candidate_count").toInt(0);
        pour_status_label_->setStyleSheet("color:#555;font-size:11px;font-weight:bold;");
        pour_status_label_->setText(QString::fromUtf8("等待顶视识别 A、B 两杯（候选 %1，标记 %2）").arg(cand).arg(tags));
      }
    } else if (!hardware_) {
      pour_status_label_->setStyleSheet("color:#1565c0;font-size:11px;font-weight:bold;");
      pour_status_label_->setText(QString::fromUtf8("仿真模式：A = 仿真杯子位 · B = 仿真托盘位（支持直接预演）"));
    }
    backend_error_reason_ = obj.value("error_reason").toString().trimmed();
    const bool fresh = !mode_switching_ && (std::chrono::steady_clock::now() - last_state_ <= std::chrono::seconds(2));
    refresh_error_banner(fresh);

    if (!obj.contains("recommended_reason") && !obj.contains("grasp_pitch_mode")) return;

    const QString reason = obj.value("recommended_reason").toString();
    if (obj.value("recommended_pitch_deg").isDouble()) {
      has_recommended_ = true;
      recommended_pitch_ = obj.value("recommended_pitch_deg").toDouble();
      recommended_label_->setStyleSheet("color:#1565c0;font-weight:bold;");
      recommended_label_->setText(QString::fromUtf8("系统推荐：") + reason);
    } else {
      has_recommended_ = false;
      const bool waiting = reason.contains(QString::fromUtf8("等待"));
      recommended_label_->setStyleSheet(waiting ? "color:#666;font-weight:bold;" : "color:#c62828;font-weight:bold;");
      recommended_label_->setText(QString::fromUtf8("系统推荐：") + (reason.isEmpty() ? QString::fromUtf8("暂无") : reason));
    }

    if (!params_synced_) {
      const QSignalBlocker b1(pitch_mode_), b2(pitch_spin_), b3(grasp_z_spin_), b4(place_z_spin_), b5(grasp_radial_spin_), b6(speed_spin_), b7(grasp_close_spin_);
      const bool manual = obj.value("grasp_pitch_mode").toString() == "manual";
      pitch_mode_->setCurrentIndex(manual ? 1 : 0);
      if (manual && obj.value("grasp_pitch_deg").isDouble()) {
        pitch_spin_->setValue(obj.value("grasp_pitch_deg").toDouble());
      } else if (has_recommended_) {
        pitch_spin_->setValue(recommended_pitch_);
      }
      if (obj.value("grasp_radial_offset_m").isDouble()) {
        grasp_radial_spin_->setValue(std::round(obj.value("grasp_radial_offset_m").toDouble() * 10000.0) / 10.0);
      }
      if (obj.value("grasp_z_offset_m").isDouble()) {
        grasp_z_spin_->setValue(std::round(obj.value("grasp_z_offset_m").toDouble() * 10000.0) / 10.0);
      }
      if (obj.value("place_z_offset_m").isDouble()) {
        place_z_spin_->setValue(std::round(obj.value("place_z_offset_m").toDouble() * 10000.0) / 10.0);
      }
      if (obj.value("grasp_close_margin_m").isDouble()) {
        grasp_close_spin_->setValue(std::round(obj.value("grasp_close_margin_m").toDouble() * 10000.0) / 10.0);
      }
      if (obj.value("motion_speed_scale").isDouble()) {
        speed_spin_->setValue(std::round(obj.value("motion_speed_scale").toDouble() * 100.0));
      }
      if (obj.contains("ibvs_enabled") && hardware_) {
        const QSignalBlocker b_cam(hw_camera_mode_);
        hw_camera_mode_->setCurrentIndex(obj.value("ibvs_enabled").toBool() ? 0 : 1);
      }
      params_synced_ = true;
    } else if (pitch_mode_->currentIndex() == 0 && has_recommended_) {
      const QSignalBlocker blocker(pitch_spin_);
      pitch_spin_->setValue(recommended_pitch_);
    }
    update_strategy_hint();
  }

  void bind() {
    if (pending_) { pending_client_->remove_pending_request(pending_id_); pending_ = false; }
    auto ns = namespace_->text().trimmed();
    while (ns.startsWith('/')) ns.remove(0, 1);
    while (ns.endsWith('/')) ns.chop(1);
    const auto prefix = std::string("/") + ns.toStdString();
    try {
      auto stop_client = node_->create_client<Trigger>(prefix + "/safety_stop");
      auto home_client = node_->create_client<Trigger>(prefix + "/stop_and_home");
      auto run_client = node_->create_client<Trigger>(prefix + "/replay");
      auto return_client = node_->create_client<Trigger>(prefix + "/home");
      auto release_client = node_->create_client<Trigger>(prefix + "/safety_release");
      auto enable_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/enable") : nullptr;
      auto disable_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/disable") : nullptr;
      auto connect_hw_dual_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/connect_hardware_dual") : nullptr;
      auto connect_hw_overhead_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/connect_hardware_overhead") : nullptr;
      auto switch_sim_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/switch_simulation") : nullptr;
      auto random_scene_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/randomize_scene") : nullptr;
      auto move_fwd_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/move_forward") : nullptr;
      auto move_bwd_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/move_backward") : nullptr;
      auto move_left_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/move_left") : nullptr;
      auto move_right_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/move_right") : nullptr;
      auto move_target_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/move_to_target") : nullptr;
      auto locate_head_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/locate_head") : nullptr;
      auto serve_mouth_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/serve_to_mouth") : nullptr;
      auto retract_mouth_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/retract_from_mouth") : nullptr;
      auto pour_ab_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/pour_ab") : nullptr;
      auto pour_ba_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/pour_ba") : nullptr;
      auto voice_listen_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/voice/listen") : nullptr;
      auto voice_listen_llm_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/voice/listen_llm") : nullptr;
      auto voice_cont_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/voice/toggle_continuous") : nullptr;
      auto llm_cancel_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/llm/cancel") : nullptr;
      auto llm_prompt_pub = stop_only_ ? node_->create_publisher<std_msgs::msg::String>(prefix + "/llm/prompt", 10) : nullptr;
      auto llm_sub = stop_only_ ? node_->create_subscription<std_msgs::msg::String>(
        prefix + "/llm/state", rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) { handle_llm_json(msg->data); }) : nullptr;
      auto vision_gesture_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/vision/toggle_gesture") : nullptr;
      auto vision_face_client = stop_only_ ? node_->create_client<Trigger>(prefix + "/vision/toggle_face") : nullptr;
      auto set_params_client = stop_only_ ? node_->create_client<SetParameters>(prefix + "/physics/set_parameters") : nullptr;
      auto voice_sub = stop_only_ ? node_->create_subscription<std_msgs::msg::String>(
        prefix + "/voice/state", rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) { handle_voice_json(msg->data); }) : nullptr;
      auto vision_sub = stop_only_ ? node_->create_subscription<std_msgs::msg::String>(
        prefix + "/vision/state", rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) { handle_vision_json(msg->data); }) : nullptr;
      auto mode_state_sub = stop_only_ ? node_->create_subscription<std_msgs::msg::String>(
        prefix + "/mode_state", rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) { handle_mode_state_json(msg->data); }) : nullptr;
      auto status_sub = stop_only_ ? node_->create_subscription<std_msgs::msg::String>(
        prefix + "/status", rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) { handle_status_json(msg->data); }) : nullptr;
      auto subscription = node_->create_subscription<rebotarm_msgs::msg::ArmStatus>(
        prefix + "/arm_status", rclcpp::QoS(1).reliable().transient_local(),
        [this](rebotarm_msgs::msg::ArmStatus::ConstSharedPtr msg) {
          if (mode_switching_) return;
          last_state_ = std::chrono::steady_clock::now();
          idle_ = msg->state_machine == "IDLE";
          releasable_ = msg->state_machine == "SAFETY_STOPPED" && msg->enabled && msg->control_loop_active;
          hardware_ = stop_only_ && msg->mode == "hardware";
          enabled_ = msg->enabled;
          control_active_ = msg->control_loop_active;
          power_controls_->setVisible(hardware_);
          QString mode = QString::fromUtf8("仿真");
          if (hardware_) {
            mode = QString::fromUtf8("真机 + 仿真");
            if (msg->state_machine != "OFFLINE") {
              mode += enabled_ ? QString::fromUtf8(" · 电机已使能") : QString::fromUtf8(" · 电机已失能");
            }
          }
          const auto detail = stop_only_ && !msg->error_codes.empty() ? msg->error_codes.front() : msg->state_machine;
          state_->setText((stop_only_ ? mode + "  " : QString()) + QString::fromStdString(detail));
        });
      stop_client_ = stop_client;
      home_client_ = home_client;
      run_client_ = run_client;
      return_client_ = return_client;
      release_client_ = release_client;
      enable_client_ = enable_client;
      disable_client_ = disable_client;
      connect_hw_dual_client_ = connect_hw_dual_client;
      connect_hw_overhead_client_ = connect_hw_overhead_client;
      switch_sim_client_ = switch_sim_client;
      random_scene_client_ = random_scene_client;
      move_fwd_client_ = move_fwd_client;
      move_bwd_client_ = move_bwd_client;
      move_left_client_ = move_left_client;
      move_right_client_ = move_right_client;
      move_target_client_ = move_target_client;
      locate_head_client_ = locate_head_client;
      serve_mouth_client_ = serve_mouth_client;
      retract_mouth_client_ = retract_mouth_client;
      pour_ab_client_ = pour_ab_client;
      pour_ba_client_ = pour_ba_client;
      voice_listen_client_ = voice_listen_client;
      voice_listen_llm_client_ = voice_listen_llm_client;
      voice_cont_client_ = voice_cont_client;
      llm_cancel_client_ = llm_cancel_client;
      llm_prompt_pub_ = llm_prompt_pub;
      llm_sub_ = llm_sub;
      vision_gesture_client_ = vision_gesture_client;
      vision_face_client_ = vision_face_client;
      set_params_client_ = set_params_client;
      voice_sub_ = voice_sub;
      vision_sub_ = vision_sub;
      mode_state_sub_ = mode_state_sub;
      status_sub_ = status_sub;
      subscription_ = subscription;
      bound_namespace_ = ns;
      namespace_->setText(ns);
      state_->setText(QString::fromUtf8("等待控制器状态"));
      result_->clear();
      last_state_ = std::chrono::steady_clock::time_point{};
      releasable_ = false;
      idle_ = false;
      hardware_ = false;
      scene_editable_ = false;
      holding_at_mouth_ = false;
      voice_model_ready_ = false;
      voice_continuous_ = false;
      voice_llm_listening_ = false;
      llm_state_seen_ = false;
      llm_ready_ = false;
      llm_busy_ = false;
      vision_gesture_on_ = false;
      vision_face_on_ = false;
      params_synced_ = false;
      has_recommended_ = false;
      local_error_ = false;
      local_error_text_.clear();
      backend_error_reason_.clear();
      mode_switching_ = false;
      mode_switch_text_.clear();
      last_session_id_.clear();
      error_box_->clear();
      error_box_->hide();
      power_controls_->hide();
      release_->setEnabled(false);
    } catch (const std::exception &e) {
      namespace_->setText(bound_namespace_);
      result_->setText(QString::fromUtf8("命名空间无效，保留原目标：") + e.what());
    }
    stop_->setEnabled(stop_client_ && stop_client_->service_is_ready());
    home_->setEnabled(home_client_ && home_client_->service_is_ready());
  }
  void send(Client::SharedPtr client, int timeout_sec = 10) {
    if (!client || !client->service_is_ready()) {
      result_->setText(QString::fromUtf8("服务不可用")); return;
    }
    if (pending_) pending_client_->remove_pending_request(pending_id_);
    local_error_ = false;
    local_error_text_.clear();
    refresh_error_banner(false);
    result_->setText(QString::fromUtf8("请求已发送，等待控制器确认…"));
    pending_client_ = client;
    pending_ = true;
    deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    auto request = client->async_send_request(std::make_shared<Trigger::Request>(),
      [this](Client::SharedFuture future) {
        pending_ = false;
        try {
          auto response = future.get();
          const QString msg = QString::fromStdString(response->message);
          result_->setText((response->success ? QString::fromUtf8("已受理：") : QString::fromUtf8("失败：")) + msg);
          if (!response->success && stop_only_) {
            local_error_ = true;
            local_error_text_ = QString::fromUtf8("出错原因：") + msg;
            refresh_error_banner(false);
          }
        } catch (const std::exception &e) {
          result_->setText(e.what());
          if (stop_only_) {
            local_error_ = true;
            local_error_text_ = QString::fromUtf8("出错原因：") + e.what();
            refresh_error_banner(false);
          }
        }
      });
    pending_id_ = request.request_id;
  }
  QString bound_namespace_;
  QLineEdit *namespace_, *llm_input_;
  QPushButton *stop_, *home_, *release_, *run_, *return_, *enable_, *disable_, *connect_hw_, *switch_sim_, *reset_scene_, *random_scene_;
  QPushButton *move_fwd_, *move_bwd_, *move_left_, *move_right_, *move_target_;
  QPushButton *serve_mouth_, *retract_mouth_, *locate_head_, *voice_listen_, *voice_cont_, *vision_gesture_, *vision_face_;
  QPushButton *llm_send_, *llm_voice_, *llm_cancel_;
  QPushButton *pour_ab_, *pour_ba_;
  QCheckBox *auto_locate_head_;
  QPushButton *scan_toggle_, *scan_slower_, *scan_faster_;
  QWidget *power_controls_, *scan_items_widget_;
  QGroupBox *grasp_box_, *mode_controls_, *scene_box_, *move_box_, *mouth_box_, *pour_box_, *llm_box_, *voice_box_, *vision_box_, *scan_box_;
  QComboBox *pitch_mode_, *hw_camera_mode_;
  QDoubleSpinBox *pitch_spin_, *grasp_radial_spin_, *grasp_z_spin_, *place_z_spin_, *grasp_close_spin_, *speed_spin_;
  QDoubleSpinBox *cup_x_spin_, *cup_y_spin_, *tray_x_spin_, *tray_y_spin_;
  QDoubleSpinBox *move_step_spin_, *target_x_spin_, *target_y_spin_;
  QDoubleSpinBox *mouth_x_spin_, *mouth_y_spin_, *mouth_z_spin_, *mouth_dist_spin_;
  QDoubleSpinBox *pour_tilt_spin_, *pour_radial_spin_;
  QLabel *recommended_label_, *strategy_hint_, *error_box_, *llm_status_label_, *voice_status_label_, *vision_status_label_, *head_track_status_, *pour_status_label_;
  QLabel *scan_interval_label_, *scan_banner_;
  std::vector<QLabel *> scan_tiles_;
  QLabel *title_, *namespace_label_, *hint_, *state_, *result_;
  QTimer *timer_, *scan_timer_;
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  Client::SharedPtr stop_client_, home_client_, release_client_, run_client_, return_client_, pending_client_;
  Client::SharedPtr enable_client_, disable_client_, connect_hw_dual_client_, connect_hw_overhead_client_, switch_sim_client_, random_scene_client_;
  Client::SharedPtr move_fwd_client_, move_bwd_client_, move_left_client_, move_right_client_, move_target_client_;
  Client::SharedPtr serve_mouth_client_, retract_mouth_client_, locate_head_client_, voice_listen_client_, voice_listen_llm_client_, voice_cont_client_;
  Client::SharedPtr llm_cancel_client_;
  Client::SharedPtr pour_ab_client_, pour_ba_client_;
  Client::SharedPtr vision_gesture_client_, vision_face_client_;
  ParamClient::SharedPtr set_params_client_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr llm_prompt_pub_;
  rclcpp::Subscription<rebotarm_msgs::msg::ArmStatus>::SharedPtr subscription_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_, mode_state_sub_, llm_sub_, voice_sub_, vision_sub_;
  bool pending_ = false;
  bool releasable_ = false;
  bool idle_ = false;
  bool hardware_ = false;
  bool scene_editable_ = false;
  bool holding_at_mouth_ = false;
  bool voice_model_ready_ = false;
  bool voice_continuous_ = false;
  bool voice_llm_listening_ = false;
  bool llm_state_seen_ = false;
  bool llm_ready_ = false;
  bool llm_busy_ = false;
  bool vision_gesture_on_ = false;
  bool vision_face_on_ = false;
  bool scan_enabled_ = false;
  int scan_interval_ms_ = 1200;
  ScanLevel scan_level_ = ScanLevel::Groups;
  int scan_group_index_ = 0;
  int scan_item_index_ = 0;
  int scan_inner_cycles_ = 0;
  QString scan_active_group_id_;
  ScanContext scan_last_context_ = ScanContext::Offline;
  QString scan_flash_text_;
  bool scan_flash_item_ = false;
  std::chrono::steady_clock::time_point scan_last_trigger_{}, scan_flash_until_{};
  std::map<QPushButton *, QString> btn_base_styles_;
  bool enabled_ = false;
  bool control_active_ = false;
  bool stop_only_ = false;
  bool params_synced_ = false;
  bool has_recommended_ = false;
  bool local_error_ = false;
  QString local_error_text_;
  QString backend_error_reason_;
  bool mode_switching_ = false;
  QString mode_switch_text_;
  QString last_session_id_;
  double recommended_pitch_ = 25.0;
  int64_t pending_id_ = 0;
  std::chrono::steady_clock::time_point last_state_{}, deadline_{}, mode_switch_deadline_{};
};
}
PLUGINLIB_EXPORT_CLASS(rebotarm_rviz_panel::SafetyPanel, rviz_common::Panel)
