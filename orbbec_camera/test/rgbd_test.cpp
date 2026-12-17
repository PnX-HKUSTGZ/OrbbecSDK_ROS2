#include <gtest/gtest.h>

#include "orbbec_camera/ob_camera_node.h"

namespace orbbec_camera {
namespace {

class RGBDTest : public testing::Test {
 protected:
  void SetUp() override {
    info.header.frame_id = "front_color_optical_frame";
    info.header.stamp.sec = 17;
    info.header.stamp.nanosec = 123000;
    info.width = color.cols;
    info.height = color.rows;
    info.k[0] = 610.5;
    depth = ob::FrameFactory::createVideoFrame(OB_FRAME_DEPTH, OB_FORMAT_Y16, 2, 1)
                ->as<ob::DepthFrame>();
    depth->setValueScale(0.1F);
    const uint16_t values[] = {0, 12500};
    depth->updateData(reinterpret_cast<const uint8_t*>(values), sizeof(values));
  }

  sensor_msgs::msg::CameraInfo info;
  const cv::Mat color{1, 2, CV_8UC3, cv::Scalar(1, 2, 3)};
  std::shared_ptr<ob::DepthFrame> depth;
};

TEST_F(RGBDTest, UsesColorCalibrationAndConvertsAlignedDepthToMillimeters) {
  const auto msg = makeRGBD(info, color, "rgb8", *depth);

  ASSERT_NE(msg, nullptr);
  EXPECT_EQ(msg->header, info.header);
  EXPECT_EQ(msg->rgb_camera_info, info);
  EXPECT_EQ(msg->depth_camera_info, info);
  EXPECT_EQ(msg->rgb.header, info.header);
  EXPECT_EQ(msg->depth.header, info.header);
  EXPECT_EQ(msg->rgb.encoding, "rgb8");
  EXPECT_EQ(msg->depth.encoding, "16UC1");
  EXPECT_EQ(msg->rgb.step, 6U);
  EXPECT_EQ(msg->depth.step, 4U);
  EXPECT_EQ(msg->rgb.data, std::vector<uint8_t>({1, 2, 3, 1, 2, 3}));
  const auto millimeters = cv_bridge::toCvCopy(msg->depth);
  EXPECT_EQ(millimeters->image.at<uint16_t>(0, 0), 0);
  EXPECT_EQ(millimeters->image.at<uint16_t>(0, 1), 1250);
}

TEST_F(RGBDTest, ConvertsBgrWithoutChangingTheColorStream) {
  const auto msg = makeRGBD(info, color, "bgr8", *depth);
  ASSERT_NE(msg, nullptr);
  EXPECT_EQ(msg->rgb.data, std::vector<uint8_t>({3, 2, 1, 3, 2, 1}));
  EXPECT_EQ(color.at<cv::Vec3b>(0, 0), cv::Vec3b(1, 2, 3));
}

TEST_F(RGBDTest, SkipsFramesBeforeAlignmentMatchesColorSize) {
  const auto unaligned = ob::FrameFactory::createVideoFrame(OB_FRAME_DEPTH, OB_FORMAT_Y16, 4, 1);
  EXPECT_EQ(makeRGBD(info, color, "rgb8", *unaligned->as<ob::DepthFrame>()), nullptr);
}

TEST_F(RGBDTest, SkipsDisparityAndRawPhase) {
  for (const auto type : {OB_PIXEL_DISPARITY, OB_PIXEL_RAW_PHASE}) {
    depth->setPixelType(type);
    EXPECT_EQ(makeRGBD(info, color, "rgb8", *depth), nullptr);
  }
}

}  // namespace
}  // namespace orbbec_camera
