# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

```bash
# Build debug APK
./gradlew assembleDebug

# Build release APK
./gradlew assembleRelease

# Run unit tests
./gradlew test

# Run a single unit test class
./gradlew test --tests "com.example.mtk_yolov8.ExampleUnitTest"

# Run instrumented tests (requires connected device/emulator)
./gradlew connectedAndroidTest

# Run lint
./gradlew lint

# Clean build
./gradlew clean
```

## Project Architecture

**Single-activity, no fragments**: `MainActivity` directly hosts the full UI — an image picker button, `ImageView` + `DetectionOverlayView` overlay, and a results `TextView`. There is no Navigation Component or fragment back-stack in use despite navigation-related resources existing in the project.

**View binding** is enabled — use `ActivityMainBinding` instead of `findViewById`.

**Inference flow**: User picks image → `YoloDetector.detect(bitmap)` runs on background thread → results (`List<Detection>`) returned to UI thread → `DetectionOverlayView` draws bounding boxes and `TextView` shows label/score text.

## ML Integration: MediaTek NeuronPilot

The project runs YOLO object detection via MediaTek's NeuronDelegate (NPU acceleration):

- `app/libs/Android_V_neuropilot_240408.aar` — primary runtime for Android V (5.9 MB)
- `app/libs/Android_T_neuropilot_220728.aar` — runtime for Android T (7.9 MB)
- `app/libs/neuropilot_11_22.aar` — legacy version (1.5 MB)

All AARs are local file dependencies declared in `app/build.gradle.kts`. Use NeuronDelegate APIs from these libraries for inference — not plain TFLite, ONNX Runtime, or other ML runtimes.

**Active model**: `yolov5s_mtk_n8_fp32.tflite` (loaded in `YoloDetector.kt`). Additional models in `app/src/main/assets/` include `yolov8s_mtk_n6_fp32.tflite`, `yolov5s_biv_float.tflite`, and a quantized variant.

**Pipeline details** (in `YoloDetector.kt`):
- Input: bitmap resized to 640×640, converted to NCHW float ByteBuffer
- Anchor decoding uses YOLOv5s COCO defaults across 3 feature pyramid levels (stride 8/16/32)
- Confidence threshold: `0.25f`; IOU threshold for NMS: `0.45f`
- Labels sourced from `assets/labels.txt` (80 COCO classes)

`.tflite` files are excluded from APK compression (`aaptOptions` in `build.gradle.kts`) — keep this when adding new model assets.

## Key Configuration

- **Namespace / package**: `com.example.mtk_yolov8`
- **Min SDK**: 24 (Android 7.0) — no API < 24 calls
- **Target SDK**: 36
- **JVM target**: Java 11
- Add new dependencies via `gradle/libs.versions.toml`, not inline in build files
