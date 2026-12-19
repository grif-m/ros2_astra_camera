#pragma once

#include <memory>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace rclcpp { class Node; }

namespace astra_camera {

// OpenNI hands off an owned message. Only the ROS executor projects frames.
class SoftwareRegistration {
 public:
  explicit SoftwareRegistration(rclcpp::Node& node);
  ~SoftwareRegistration();
  void submit(sensor_msgs::msg::Image::ConstSharedPtr image,
              const sensor_msgs::msg::CameraInfo& info);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace astra_camera
