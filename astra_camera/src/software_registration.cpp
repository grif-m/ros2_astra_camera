#include "astra_camera/software_registration.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

#include <astra_camera_msgs/srv/get_registered_depth.hpp>
#include <opencv2/calib3d.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>

namespace astra_camera {
using Info = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Cloud = sensor_msgs::msg::PointCloud2;
using PickDepth = astra_camera_msgs::srv::GetRegisteredDepth;

namespace {
void validate(const Info& info) {
  if (!info.width || !info.height || info.k[0] <= 0 || info.k[4] <= 0 ||
      info.header.frame_id.empty() ||
      (!info.distortion_model.empty() && info.distortion_model != "plumb_bob") ||
      (!info.d.empty() && info.d.size() != 5)) {
    throw std::runtime_error("Expected calibrated pinhole or plumb_bob cameras");
  }
}

Image depthImage(const Info& info, const std::vector<float>& z) {
  Image msg;
  msg.header = info.header;
  msg.width = info.width;
  msg.height = info.height;
  msg.encoding = "32FC1";
  msg.step = info.width * sizeof(float);
  msg.data.resize(z.size() * sizeof(float));
  std::memcpy(msg.data.data(), z.data(), msg.data.size());
  return msg;
}
}  // namespace

struct SoftwareRegistration::Impl {
  explicit Impl(rclcpp::Node& n)
      : node(n), buffer(n.get_clock()), listener(buffer, &n, false) {
    const double hz = n.declare_parameter<double>("registration_rate", 5.);
    scale = n.declare_parameter<double>("inverse_depth_scale", 1.);
    offset = n.declare_parameter<double>("inverse_depth_offset", 0.);
    dx = n.declare_parameter<double>("uvc_offset_x_px", 0.);
    dy = n.declare_parameter<double>("uvc_offset_y_px", 0.);
    if (!(hz > 0 && hz <= 60 && scale > 0 && scale + 2.7 * offset > 0))
      throw std::invalid_argument("Invalid software registration parameters");
    // UVC owns the actual calibration manager, separate from the OpenNI device.
    color_sub = n.create_subscription<Info>("color/camera_info", rclcpp::SensorDataQoS(),
        [this](Info::ConstSharedPtr msg) {
          color = *msg;
          color.k[2] += dx * color.width / 640.;
          color.k[5] += dy * color.height / 480.;
        });
    aligned = n.create_publisher<Image>("depth_registered/image_raw", 1);
    calibration = n.create_publisher<Info>("depth_registered/camera_info", 1);
    cloud = n.create_publisher<Cloud>("depth_registered/points", 1);
    service = n.create_service<PickDepth>("depth_registered/get_depth",
        [this](PickDepth::Request::SharedPtr req, PickDepth::Response::SharedPtr res) {
          try {
            project();
            lookup(*req, *res);
          } catch (const std::exception& e) {
            res->message = e.what();
          }
        });
    timer = n.create_wall_timer(std::chrono::duration<double>(1. / hz), [this] {
      const bool image = aligned->get_subscription_count();
      const bool points = cloud->get_subscription_count();
      if (!image && !points && !calibration->get_subscription_count()) return;
      try {
        project();
        if (published == depth.header.stamp) return;
        calibration->publish(rgb);
        if (image) aligned->publish(depthImage(rgb, registered_z));
        if (points) publishCloud();
        published = depth.header.stamp;
      } catch (const std::exception& e) {
        RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000, "%s", e.what());
      }
    });
  }

  void updateRays(const Info& info) {
    if (depth.width == info.width && depth.height == info.height &&
        depth.k == info.k && depth.d == info.d) return;
    std::vector<cv::Point2f> pixels;
    pixels.reserve(info.width * info.height);
    for (unsigned y = 0; y < info.height; ++y)
      for (unsigned x = 0; x < info.width; ++x) pixels.emplace_back(x, y);
    cv::undistortPoints(pixels, rays, cv::Matx33d(info.k.data()), info.d);
  }

  void project() {
    // All reads of the projection buffers are in the same mutually exclusive
    // callback group. The capture thread only replaces the latest input.
    Image::ConstSharedPtr frame;
    Info info;
    {
      std::lock_guard<std::mutex> lock(mutex);
      frame = latest;
      info = latest_info;
    }
    if (!frame || !color.width) throw std::runtime_error("Waiting for depth and UVC camera info");
    if (frame == processed) return;
    validate(info);
    validate(color);
    if (frame->encoding != "16UC1" || frame->is_bigendian ||
        frame->width != info.width || frame->height != info.height ||
        frame->step < frame->width * 2 || frame->data.size() < frame->height * frame->step ||
        frame->header.frame_id != info.header.frame_id)
      throw std::runtime_error("Expected native 16UC1 depth matching CameraInfo");

    const auto tf = buffer.lookupTransform(color.header.frame_id, info.header.frame_id,
                                           tf2::TimePointZero).transform;
    const auto& q = tf.rotation;
    tf2::Matrix3x3 r(tf2::Quaternion(q.x, q.y, q.z, q.w));
    cv::Matx33f rotation;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) rotation(i,j) = r[i][j];
    const cv::Vec3f t(tf.translation.x, tf.translation.y, tf.translation.z);
    updateRays(info);
    depth = info;
    rgb = color;
    rgb.header.stamp = depth.header.stamp;
    native_z.resize(rays.size());
    transformed.resize(rays.size());
    registered_z.assign(rgb.width * rgb.height, 0.f);
    source.assign(registered_z.size(), -1);
    std::array<float,5> d{};
    std::copy(rgb.d.begin(), rgb.d.end(), d.begin());
    const auto& k = rgb.k;
    for (unsigned row = 0; row < depth.height; ++row) {
      const auto* line = frame->data.data() + row * frame->step;
      for (unsigned col = 0; col < depth.width; ++col) {
        const auto i = row * depth.width + col;
        uint16_t mm;
        std::memcpy(&mm, line + 2 * col, sizeof(mm));
        float m = mm * .001f;
        const float weight = std::clamp((m - .80f) / .30f, 0.f, 1.f);
        m /= 1.f + weight * (scale + offset * std::min(m, 2.70f) - 1.f);
        native_z[i] = m;
        if (!mm) continue;
        const auto& ray = rays[i];
        const auto p = rotation * cv::Vec3f(ray.x * m, ray.y * m, m) + t;
        if (p[2] <= .01f) continue;
        const float x = p[0]/p[2], y = p[1]/p[2], rr = x*x + y*y;
        const float radial = 1.f + rr * (d[0] + rr * (d[1] + rr*d[4]));
        const float u = (x*radial + 2*d[2]*x*y + d[3]*(rr + 2*x*x))*k[0] + k[2];
        const float v = (y*radial + d[2]*(rr + 2*y*y) + 2*d[3]*x*y)*k[4] + k[5];
        if (!(u >= -.5f && u < rgb.width-.5f && v >= -.5f && v < rgb.height-.5f)) continue;
        const auto j = std::lrint(v) * rgb.width + std::lrint(u);
        if (registered_z[j] && registered_z[j] < p[2]) continue;
        registered_z[j] = p[2];
        source[j] = i;
        transformed[i] = p;
      }
    }
    processed = frame;
  }

  void lookup(const PickDepth::Request& req, PickDepth::Response& res) const {
    if (req.u >= req.image_width || req.v >= req.image_height || req.search_radius > 128)
      throw std::invalid_argument("Invalid RGB pixel or search radius");
    const int w = rgb.width, h = rgb.height, radius = req.search_radius;
    const int u = std::min<int>(w-1, std::lrint(double(req.u)*w/req.image_width));
    const int v = std::min<int>(h-1, std::lrint(double(req.v)*h/req.image_height));
    int best = radius*radius+1, index = -1;
    for (int y = std::max(0, v-radius); y <= std::min(h-1, v+radius); ++y)
      for (int x = std::max(0, u-radius); x <= std::min(w-1, u+radius); ++x) {
        const int distance = (x-u)*(x-u) + (y-v)*(y-v);
        if (source[y*w+x] >= 0 && distance < best) {
          best = distance;
          index = source[y*w+x];
        }
      }
    if (index < 0) throw std::runtime_error("No depth near this color pixel");
    res.depth_u = index % depth.width;
    res.depth_v = index / depth.width;
    res.depth = depthImage(depth, native_z);
    res.depth_info = depth;
    res.color_info = rgb;
    res.success = true;
  }

  void publishCloud() {
    Cloud msg;
    msg.header = rgb.header;
    msg.height = rgb.height;
    msg.width = rgb.width;
    sensor_msgs::PointCloud2Modifier modifier(msg);
    using Field = sensor_msgs::msg::PointField;
    modifier.setPointCloud2Fields(3, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
                                 "z", 1, Field::FLOAT32);
    const auto missing = cv::Vec3f::all(std::numeric_limits<float>::quiet_NaN());
    for (size_t j = 0; j < source.size(); ++j) {
      const auto& p = source[j] < 0 ? missing : transformed[source[j]];
      std::memcpy(msg.data.data() + j * msg.point_step, p.val, 3 * sizeof(float));
    }
    cloud->publish(msg);
  }

  rclcpp::Node& node;
  tf2_ros::Buffer buffer;
  tf2_ros::TransformListener listener;
  float scale, offset, dx, dy;
  std::mutex mutex;
  Image::ConstSharedPtr latest, processed;
  Info latest_info, color, depth, rgb;
  builtin_interfaces::msg::Time published;
  std::vector<cv::Point2f> rays;
  std::vector<cv::Vec3f> transformed;
  std::vector<float> native_z, registered_z;
  std::vector<int> source;
  rclcpp::Subscription<Info>::SharedPtr color_sub;
  rclcpp::Publisher<Image>::SharedPtr aligned;
  rclcpp::Publisher<Info>::SharedPtr calibration;
  rclcpp::Publisher<Cloud>::SharedPtr cloud;
  rclcpp::Service<PickDepth>::SharedPtr service;
  rclcpp::TimerBase::SharedPtr timer;
};

SoftwareRegistration::SoftwareRegistration(rclcpp::Node& node)
    : impl_(std::make_unique<Impl>(node)) {}
SoftwareRegistration::~SoftwareRegistration() = default;

void SoftwareRegistration::submit(Image::ConstSharedPtr image, const Info& info) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->latest = std::move(image);
  impl_->latest_info = info;
}
}  // namespace astra_camera
