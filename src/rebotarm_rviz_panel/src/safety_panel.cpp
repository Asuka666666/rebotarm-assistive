#include <chrono>
#include <memory>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>
#include <rviz_common/panel.hpp>
#include <rviz_common/config.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <rebotarm_msgs/msg/arm_status.hpp>

namespace rebotarm_rviz_panel {
class SafetyPanel : public rviz_common::Panel {
public:
  explicit SafetyPanel(QWidget *parent = nullptr) : Panel(parent) {
    auto *layout = new QVBoxLayout(this);
    title_ = new QLabel(QString::fromUtf8("机械臂停止与复位"));
    layout->addWidget(title_);
    namespace_ = new QLineEdit(qEnvironmentVariable("REBOTARM_SAFETY_NAMESPACE", "rebotarm"));
    namespace_label_ = new QLabel(QString::fromUtf8("机械臂命名空间"));
    layout->addWidget(namespace_label_);
    layout->addWidget(namespace_);
    stop_ = new QPushButton(QString::fromUtf8("软件急停 / 中断复位"));
    stop_->setMinimumHeight(52);
    stop_->setStyleSheet("background:#b71c1c;color:white;font-size:18px;font-weight:bold;");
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
    node_ = std::make_shared<rclcpp::Node>("rebotarm_rviz_safety", rclcpp::NodeOptions().use_global_arguments(false));
    executor_.add_node(node_);
    connect(namespace_, &QLineEdit::editingFinished, this, [this]() {
      if (namespace_->text() != bound_namespace_) { bind(); Q_EMIT configChanged(); }
    });
    connect(stop_, &QPushButton::clicked, this, [this]() { send(stop_client_); });
    connect(home_, &QPushButton::clicked, this, [this]() { send(home_client_); });
    connect(run_, &QPushButton::clicked, this, [this]() { send(run_client_); });
    connect(return_, &QPushButton::clicked, this, [this]() { send(return_client_); });
    connect(release_, &QPushButton::clicked, this, [this]() { send(release_client_); });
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
    bind();
    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, [this]() {
      executor_.spin_some(std::chrono::milliseconds(2));
      stop_->setEnabled(stop_client_ && stop_client_->service_is_ready());
      home_->setEnabled(home_client_ && home_client_->service_is_ready());
      const bool fresh = std::chrono::steady_clock::now() - last_state_ <= std::chrono::seconds(2);
      const bool idle = fresh && idle_ && !pending_;
      const bool can_move = idle && (!hardware_ || (enabled_ && control_active_));
      run_->setEnabled(can_move && run_client_ && run_client_->service_is_ready());
      return_->setEnabled(can_move && return_client_ && return_client_->service_is_ready());
      enable_->setEnabled(idle && hardware_ && !enabled_ && enable_client_ && enable_client_->service_is_ready());
      disable_->setEnabled(idle && hardware_ && enabled_ && disable_client_ && disable_client_->service_is_ready());
      release_->setEnabled(fresh && releasable_ && !pending_ && release_client_ && release_client_->service_is_ready());
      if (std::chrono::steady_clock::now() - last_state_ > std::chrono::seconds(2)) {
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
    // QWidget teardown can emit editingFinished after ROS members are destroyed.
    QObject::disconnect(namespace_, nullptr, this, nullptr);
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
private:
  using Trigger = std_srvs::srv::Trigger;
  using Client = rclcpp::Client<Trigger>;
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
      auto subscription = node_->create_subscription<rebotarm_msgs::msg::ArmStatus>(
        prefix + "/arm_status", rclcpp::QoS(1).reliable().transient_local(),
        [this](rebotarm_msgs::msg::ArmStatus::ConstSharedPtr msg) {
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
      subscription_ = subscription;
      bound_namespace_ = ns;
      namespace_->setText(ns);
      state_->setText(QString::fromUtf8("等待控制器状态"));
      result_->clear();
      last_state_ = std::chrono::steady_clock::time_point{};
      releasable_ = false;
      idle_ = false;
      hardware_ = false;
      power_controls_->hide();
      release_->setEnabled(false);
    } catch (const std::exception &e) {
      namespace_->setText(bound_namespace_);
      result_->setText(QString::fromUtf8("命名空间无效，保留原目标：") + e.what());
    }
    stop_->setEnabled(stop_client_ && stop_client_->service_is_ready());
    home_->setEnabled(home_client_ && home_client_->service_is_ready());
  }
  void send(Client::SharedPtr client) {
    if (!client || !client->service_is_ready()) {
      result_->setText(QString::fromUtf8("服务不可用")); return;
    }
    if (pending_) pending_client_->remove_pending_request(pending_id_);
    result_->setText(QString::fromUtf8("请求已发送，等待控制器确认…"));
    pending_client_ = client;
    pending_ = true;
    deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto request = client->async_send_request(std::make_shared<Trigger::Request>(),
      [this](Client::SharedFuture future) {
        pending_ = false;
        try {
          auto response = future.get();
          result_->setText((response->success ? QString::fromUtf8("已受理：") : QString::fromUtf8("失败：")) +
                          QString::fromStdString(response->message));
        } catch (const std::exception &e) { result_->setText(e.what()); }
      });
    pending_id_ = request.request_id;
  }
  QString bound_namespace_;
  QLineEdit *namespace_;
  QPushButton *stop_, *home_, *release_, *run_, *return_, *enable_, *disable_;
  QWidget *power_controls_;
  QLabel *title_, *namespace_label_, *hint_, *state_, *result_;
  QTimer *timer_;
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  Client::SharedPtr stop_client_, home_client_, release_client_, run_client_, return_client_, pending_client_;
  Client::SharedPtr enable_client_, disable_client_;
  rclcpp::Subscription<rebotarm_msgs::msg::ArmStatus>::SharedPtr subscription_;
  bool pending_ = false;
  bool releasable_ = false;
  bool idle_ = false;
  bool hardware_ = false;
  bool enabled_ = false;
  bool control_active_ = false;
  bool stop_only_ = false;
  int64_t pending_id_ = 0;
  std::chrono::steady_clock::time_point last_state_{}, deadline_{};
};
}
PLUGINLIB_EXPORT_CLASS(rebotarm_rviz_panel::SafetyPanel, rviz_common::Panel)
