# Coaching KG Mobile


## Modules

- **`app`**: Android UI, storage selection, MediaPipe video inference, batch orchestration, `.srt` export. Entry point is `MainActivity`; batch logic lives in `MobileBatchProcessor`.
- **`pipeline-core`**: Pure Kotlin deterministic pipeline logic (mirrors `src/core/` and `src/video_inference.py`). Contains `GeometricAnalyzer`, `LandmarkSmoother`/`OneEuroFilter`, `CorrectionSystem`, `SubtitleAssembler`, `SrtFormatter`, and all data models.
- **`graph-runtime`**: Knowledge graph query runtime. `LocalKgRuntime` reads a pre-baked `kg_data.json` asset and evaluates phase/error conditions with `ExpressionEvaluator`. Note that Neo4j is not used on mobile: `Neo4jGraphRuntime` is a thin wrapper around it kept for interface compatibility; it does not connect to Neo4j; calling `evaluatePose()` delegates directly to `LocalKgRuntime`. `GraphCypher.kt` retains the original APOC Cypher query as a reference (not used).


## Build Baseline

| Tool | Version |
|---|---|
| Android Gradle Plugin | `8.7.3` |
| Gradle wrapper | `8.9` |
| JDK | `17` |
| MediaPipe Tasks Vision | `0.10.21` |


## Build

Requirements: JDK 17 and the Android SDK (API 35). Android Studio provides the SDK; from the command line, set `ANDROID_HOME` or create `mobile/local.properties` containing `sdk.dir=<path to the Android SDK>`.

```bash
cd mobile
./gradlew assembleRelease
```

Use the release build to reproduce the profiling results.