#include <chrono>
#include <memory>
#include <string>

#include <QDockWidget>
#include <QImage>
#include <QLabel>
#include <QMainWindow>
#include <QPixmap>
#include <QResizeEvent>
#include <QSizePolicy>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace rebotarm_rviz_panel {
class CameraPanel : public rviz_common::Panel {
public:
  explicit CameraPanel(QWidget *parent = nullptr) : rviz_common::Panel(parent) {
    setMinimumWidth(340);
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(6, 6, 6, 6);
    layout->setSpacing(6);

    auto make_header = [this](const char *text) {
      auto *label = new QLabel(QString::fromUtf8(text), this);
      label->setStyleSheet("font-weight:bold;color:#1f2937;padding:2px 0;");
      return label;
    };
    auto make_view = [this](const char *placeholder) {
      auto *label = new QLabel(QString::fromUtf8(placeholder), this);
      label->setAlignment(Qt::AlignCenter);
      label->setWordWrap(true);
      label->setMinimumSize(320, 190);
      label->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Expanding);
      label->setStyleSheet(
        "background:#111418;color:#9aa4b2;border:1px solid #333b48;border-radius:4px;");
      return label;
    };

    layout->addWidget(make_header("顶部相机（ArUco 桌视）"));
    overhead_view_ = make_view("等待顶部相机画面…");
    layout->addWidget(overhead_view_, 1);

    layout->addWidget(make_header("腕部相机（IBVS 精对中）"));
    wrist_view_ = make_view("等待腕部相机画面\n（纯顶视模式未启用）");
    layout->addWidget(wrist_view_, 1);

    node_ = std::make_shared<rclcpp::Node>(
      "rebotarm_rviz_cameras", rclcpp::NodeOptions().use_global_arguments(false));
    executor_.add_node(node_);
    bind();

    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, [this]() {
      executor_.spin_some(std::chrono::milliseconds(2));
      const auto now = std::chrono::steady_clock::now();
      if (has_overhead_ && now - last_overhead_ > std::chrono::seconds(4)) {
        has_overhead_ = false;
        overhead_image_ = QImage();
        overhead_view_->setPixmap(QPixmap());
        overhead_view_->setText(QString::fromUtf8("顶部相机画面已中断"));
      }
      if (has_wrist_ && now - last_wrist_ > std::chrono::seconds(4)) {
        has_wrist_ = false;
        wrist_image_ = QImage();
        wrist_view_->setPixmap(QPixmap());
        wrist_view_->setText(QString::fromUtf8("等待腕部相机画面\n（纯顶视模式未启用）"));
      }
    });
    timer_->start(33);

    // Automatically place this panel on the right side of the RViz window on first attach
    // so controls stay on the left, 3D scene in the middle, and both camera feeds on the right.
    QTimer::singleShot(0, this, [this]() { dock_right_once(); });
  }

  ~CameraPanel() override {
    QObject::disconnect(timer_, nullptr, this, nullptr);
    timer_->stop();
    overhead_sub_.reset();
    wrist_sub_.reset();
    executor_.remove_node(node_);
  }

  void save(rviz_common::Config config) const override {
    Panel::save(config);
    config.mapSetValue("Overhead Topic", QString::fromStdString(overhead_topic_));
    config.mapSetValue("Wrist Topic", QString::fromStdString(wrist_topic_));
  }

  void load(const rviz_common::Config &config) override {
    Panel::load(config);
    QString val;
    bool changed = false;
    if (config.mapGetString("Overhead Topic", &val) && !val.trimmed().isEmpty()) {
      overhead_topic_ = val.trimmed().toStdString();
      changed = true;
    }
    if (config.mapGetString("Wrist Topic", &val) && !val.trimmed().isEmpty()) {
      wrist_topic_ = val.trimmed().toStdString();
      changed = true;
    }
    if (changed) bind();
    QTimer::singleShot(0, this, [this]() { dock_right_once(); });
  }

protected:
  void resizeEvent(QResizeEvent *event) override {
    rviz_common::Panel::resizeEvent(event);
    render_view(overhead_view_, overhead_image_);
    render_view(wrist_view_, wrist_image_);
  }

private:
  static QImage to_qimage(const sensor_msgs::msg::Image &msg) {
    if (msg.width == 0 || msg.height == 0 || msg.data.empty()) return QImage();
    if (msg.encoding == "bgr8" && msg.step >= msg.width * 3) {
      QImage bgr(msg.data.data(), static_cast<int>(msg.width), static_cast<int>(msg.height),
                 static_cast<int>(msg.step), QImage::Format_RGB888);
      return bgr.rgbSwapped();
    }
    if (msg.encoding == "rgb8" && msg.step >= msg.width * 3) {
      QImage rgb(msg.data.data(), static_cast<int>(msg.width), static_cast<int>(msg.height),
                 static_cast<int>(msg.step), QImage::Format_RGB888);
      return rgb.copy();
    }
    return QImage();
  }

  static void render_view(QLabel *view, const QImage &img) {
    if (img.isNull() || !view) return;
    const QSize target = view->contentsRect().size();
    if (target.width() < 8 || target.height() < 8) return;
    view->setPixmap(QPixmap::fromImage(img).scaled(target, Qt::KeepAspectRatio, Qt::SmoothTransformation));
  }

  void dock_right_once() {
    if (docked_right_) return;
    QWidget *w = parentWidget();
    QDockWidget *dock = nullptr;
    while (w) {
      if (!dock) dock = qobject_cast<QDockWidget *>(w);
      if (auto *main_win = qobject_cast<QMainWindow *>(w)) {
        if (dock) {
          if (main_win->dockWidgetArea(dock) != Qt::RightDockWidgetArea) {
            main_win->addDockWidget(Qt::RightDockWidgetArea, dock);
          }
          main_win->resizeDocks({dock}, {420}, Qt::Horizontal);
          docked_right_ = true;
        }
        return;
      }
      w = w->parentWidget();
    }
  }

  void bind() {
    overhead_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(
      overhead_topic_, rclcpp::QoS(1),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
        QImage img = to_qimage(*msg);
        if (img.isNull()) return;
        overhead_image_ = std::move(img);
        has_overhead_ = true;
        last_overhead_ = std::chrono::steady_clock::now();
        render_view(overhead_view_, overhead_image_);
      });
    wrist_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(
      wrist_topic_, rclcpp::QoS(1),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
        QImage img = to_qimage(*msg);
        if (img.isNull()) return;
        wrist_image_ = std::move(img);
        has_wrist_ = true;
        last_wrist_ = std::chrono::steady_clock::now();
        render_view(wrist_view_, wrist_image_);
      });
  }

  std::string overhead_topic_ = "/tabletop/annotated_image";
  std::string wrist_topic_ = "/wrist/annotated_image";
  QLabel *overhead_view_ = nullptr;
  QLabel *wrist_view_ = nullptr;
  QImage overhead_image_;
  QImage wrist_image_;
  QTimer *timer_ = nullptr;
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr overhead_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr wrist_sub_;
  bool has_overhead_ = false;
  bool has_wrist_ = false;
  bool docked_right_ = false;
  std::chrono::steady_clock::time_point last_overhead_{};
  std::chrono::steady_clock::time_point last_wrist_{};
};
}
PLUGINLIB_EXPORT_CLASS(rebotarm_rviz_panel::CameraPanel, rviz_common::Panel)
