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

**Single-activity, no fragments**: `MainActivity` directly hosts the full UI — an image picker button, `ImageView` + `DetectionOverlayView` overlay, and a results `TextView`. No Navigation Component or fragment back-stack despite navigation-related resources existing in the project.

**View binding** is enabled — use `ActivityMainBinding` instead of `findViewById`.

**Dual-detector inference flow**:
1. User picks image → two `YoloDetector` instances run sequentially on a background thread
2. `bottleDetector` (RED boxes, `bottle_labels.txt`) detects bottle types
3. `capDetector` (GREEN boxes, `cap_labels.txt`) detects caps
4. Results merged → `DetectionOverlayView` draws all bounding boxes
5. `DetectionAnalyzer.analyze(bottleResults, capResults)` groups overlapping cap bboxes (union-find) and matches each group to the highest-IoU bottle, returning a `Map<String, Int>` of bottle label → cap count

## ML Integration: MediaTek NeuronPilot

Inference runs via MediaTek's NeuronDelegate (NPU acceleration). The active AAR is:

- `app/libs/Android_V_neuropilot_240408.aar` — Android V runtime (currently active)
- `app/libs/Android_T_neuropilot_220728.aar` — Android T runtime (commented out in `build.gradle.kts`)
- `app/libs/neuropilot_11_22.aar` — legacy version

Use `com.mediatek.neuropilot_V.Interpreter` and `NeuronDelegate` from these AARs — not plain TFLite, ONNX Runtime, or other ML runtimes.

**Active models** (loaded in `MainActivity.kt`):
- `yolov8s_bottle_0703.tflite` — bottle detector
- `yolov8s_bottle_cap_20260417.tflite` — cap detector

**YoloDetector pipeline** (`YoloDetector.kt`):
- Input: bitmap letterboxed to 640×640 with gray (114,114,114) padding, then converted to NCHW float ByteBuffer
- Handles two output tensor shapes automatically:
  - **4D** `[1, 64+C, gridH, gridW]` — YOLOv8 DFL per-feature-level output; channels 0–63 are DFL box bins (16 bins × 4 directions), channels 64+ are class logits
  - **3D** `[1, 4+C, numAnchors]` — pre-decoded combined output; channels 0–3 are cx/cy/w/h in letterboxed pixels
- Confidence threshold: `0.25f`; IOU threshold for NMS: `0.45f`
- NMS is applied per-class across all output tensors combined

`.tflite` files are excluded from APK compression (`androidResources { noCompress += "tflite" }` in `build.gradle.kts`) — keep this when adding new model assets.

## Key Configuration

- **Namespace / package**: `com.example.mtk_yolov8`
- **Min SDK**: 24 (Android 7.0) — no API < 24 calls
- **Target SDK**: 36
- **JVM target**: Java 11
- Add new dependencies via `gradle/libs.versions.toml`, not inline in build files
