# Comparison methods

Reference implementations of the methods compared in the paper.

| Method | Repository |
|---|---|
| Faster R-CNN (ResNet-50) | [rbgirshick/py-faster-rcnn](https://github.com/rbgirshick/py-faster-rcnn); PyTorch: `fasterrcnn_resnet50_fpn` in [pytorch/vision](https://github.com/pytorch/vision) |
| SSD300 (VGG16) | [weiliu89/caffe](https://github.com/weiliu89/caffe); [amdegroot/ssd.pytorch](https://github.com/amdegroot/ssd.pytorch) |
| YOLOv5s | [ultralytics/yolov5](https://github.com/ultralytics/yolov5) |
| YOLOv8s, YOLOv11s | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) |
| EfficientDet-D0 | [google/automl](https://github.com/google/automl) |
| RT-DETR-R18 | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) |
| ByteTrack | [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack) |
| StrongSORT | [dyhBUPT/StrongSORT](https://github.com/dyhBUPT/StrongSORT) |
| BoT-SORT | [NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT) |
| OCSort | [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) |
| DeepOCSort | [GerardMaggiolino/Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT) |

The detectors were trained on the same training split with the same schedule and evaluated at 640 × 640 (SSD300 at 300 × 300) with confidence 0.25 and NMS IoU 0.5. The trackers used the same detections.
