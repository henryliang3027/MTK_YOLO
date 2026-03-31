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

# Run instrumented tests (requires connected device/emulator)
./gradlew connectedAndroidTest

# Run a single unit test class
./gradlew test --tests "com.example.mtk_yolo.ExampleUnitTest"

# Run lint
./gradlew lint

# Clean build
./gradlew clean
```

## Project Architecture

**Single-activity navigation pattern**: `MainActivity` hosts a `NavHostFragment`; all screens are Fragments navigated via Android Navigation Component (`nav_graph.xml`).

**View binding** is enabled — use `FragmentXxxBinding` / `ActivityMainBinding` generated classes instead of `findViewById`.

## MediaTek Neuropilot (ML Integration)

The project's purpose is YOLO object detection using MediaTek's Neuropilot SDK:

- `app/libs/Android_V_neuropilot_240408.aar` — primary Neuropilot runtime (5.9 MB)
- `app/libs/neuropilot_11_22.aar` — older Neuropilot version (1.5 MB)

Both AARs are local file dependencies declared in `app/build.gradle.kts`. When adding ML inference, use the Neuropilot APIs from these libraries rather than TensorFlow Lite or ONNX Runtime.

## Key Configuration

- **Min SDK**: 24 (Android 7.0) — no API < 24 calls
- **Target SDK**: 36
- **JVM target**: Java 11
- Version catalog is in `gradle/libs.versions.toml` — add new dependencies there, not inline in build files
