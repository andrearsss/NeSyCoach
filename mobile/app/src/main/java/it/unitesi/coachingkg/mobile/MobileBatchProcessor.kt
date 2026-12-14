package it.unitesi.coachingkg.mobile

import android.content.Context
import android.net.Uri
import android.util.Log
import androidx.documentfile.provider.DocumentFile
import it.unitesi.coachingkg.core.model.BatchJobResult
import it.unitesi.coachingkg.core.model.BatchJobSpec
import it.unitesi.coachingkg.core.model.ExerciseType
import it.unitesi.coachingkg.core.model.PoseLandmarkIndex
import it.unitesi.coachingkg.core.pipeline.CorrectionSystem
import it.unitesi.coachingkg.core.pipeline.GeometricAnalyzer
import it.unitesi.coachingkg.core.pipeline.LandmarkSmoother
import it.unitesi.coachingkg.core.pipeline.SrtFormatter
import it.unitesi.coachingkg.core.pipeline.SubtitleAssembler
import it.unitesi.coachingkg.graph.Neo4jFeasibilityReport
import it.unitesi.coachingkg.graph.Neo4jGraphRuntime
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.sqrt

private const val TAG = "MobileBatch"
private const val WARMUP_FRAMES = 30

// Parity-debug CSV column order. Must match the Python dump exactly.
private val DEBUG_LANDMARKS = listOf(
    "lshoulder" to PoseLandmarkIndex.LEFT_SHOULDER,
    "rshoulder" to PoseLandmarkIndex.RIGHT_SHOULDER,
    "lhip" to PoseLandmarkIndex.LEFT_HIP,
    "rhip" to PoseLandmarkIndex.RIGHT_HIP,
    "lknee" to PoseLandmarkIndex.LEFT_KNEE,
    "rknee" to PoseLandmarkIndex.RIGHT_KNEE,
    "lankle" to PoseLandmarkIndex.LEFT_ANKLE,
    "rankle" to PoseLandmarkIndex.RIGHT_ANKLE,
)
private val DEBUG_CSV_HEADER: String = buildString {
    append("frame_index,timestamp_ms")
    DEBUG_LANDMARKS.forEach { (name, _) ->
        append(",sm_${name}_wx,sm_${name}_wy,sm_${name}_wz")
    }
    append(",sm_lhip_n_y,sm_lknee_n_y")
    append(",knee_angle,hip_angle,trunk_f_lean")
    append(",knee_distance,ankle_distance,wrist_feet_distance,elbow_head_offset")
    append(",knee_velocity,hip_velocity")
    append(",phase,correction")
}

private val PROFILING_FRAME_HEADER =
    "frame,frame_preparation_ms,pose_inference_ms,smoothing_ms," +
    "geometric_analysis_ms,graph_query_ms,correction_logic_ms,end_to_end_ms,peak_rss_mb"

private val PROFILING_STAGE_NAMES = listOf(
    "frame_preparation", "pose_inference", "smoothing",
    "geometric_analysis", "graph_query", "correction_logic", "end_to_end"
)

private fun fmt(value: Double?): String =
    if (value == null) "" else String.format(Locale.ROOT, "%.6f", value)

private fun csvField(value: String): String {
    val needsQuote = value.contains(',') || value.contains('"') || value.contains('\n')
    return if (!needsQuote) value
    else "\"" + value.replace("\"", "\"\"") + "\""
}

private fun processRssMb(): Double = try {
    val line = java.io.File("/proc/self/status").useLines { lines ->
        lines.firstOrNull { it.startsWith("VmRSS:") }
    } ?: return@processRssMb 0.0
    // "VmRSS:   123456 kB"
    line.replace("VmRSS:", "").trim().split("\\s+".toRegex()).firstOrNull()
        ?.toLongOrNull()?.div(1024.0) ?: 0.0
} catch (_: Exception) { 0.0 }

private fun percentile(sorted: List<Double>, pct: Double): Double {
    if (sorted.isEmpty()) return 0.0
    val k = (sorted.size - 1) * pct / 100.0
    val lo = k.toInt()
    val hi = minOf(lo + 1, sorted.size - 1)
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (k - lo)
}

private data class StageStats(
    val mean: Double, val median: Double, val std: Double, val p95: Double, val p99: Double
)

private fun stageStats(values: List<Double>): StageStats {
    if (values.isEmpty()) return StageStats(0.0, 0.0, 0.0, 0.0, 0.0)
    val sorted = values.sorted()
    val mean = sorted.average()
    val median = percentile(sorted, 50.0)
    val std = if (sorted.size > 1) {
        sqrt(sorted.sumOf { (it - mean) * (it - mean) } / (sorted.size - 1))
    } else 0.0
    return StageStats(mean, median, std, percentile(sorted, 95.0), percentile(sorted, 99.0))
}

private fun buildProfilingCsvs(
    frameRows: List<DoubleArray>,  // indexed: [frame_preparation, inference, smooth, analysis, graph, correction, e2e, peakRss]
    memBaselineMb: Double
): Pair<String, String> {
    // frames CSV
    val framesSb = StringBuilder(PROFILING_FRAME_HEADER).append('\n')
    frameRows.forEachIndexed { idx, row ->
        framesSb.append(idx)
        row.forEach { framesSb.append(',').append(String.format(Locale.ROOT, "%.3f", it)) }
        framesSb.append('\n')
    }

    // per-stage accumulators (indices 0–6 = stages, 7 = peakRss)
    val stageAccum = Array(PROFILING_STAGE_NAMES.size) { i -> frameRows.map { it[i] } }
    val peakRssValues = frameRows.map { it[7] }

    val throughput = if (frameRows.isNotEmpty()) {
        // e2e column (index 6) is ms; sum = total elapsed ms
        val totalMs = frameRows.sumOf { it[6] }
        if (totalMs > 0) frameRows.size * 1000.0 / totalMs else 0.0
    } else 0.0

    val memPeak = peakRssValues.maxOrNull() ?: memBaselineMb
    val memMean = if (peakRssValues.isEmpty()) memBaselineMb else peakRssValues.average()

    val summarySb = StringBuilder("metric,mean,median,std,p95,p99\n")
    PROFILING_STAGE_NAMES.forEachIndexed { i, name ->
        val s = stageStats(stageAccum[i])
        summarySb.append("latency_${name}_ms,")
            .append(String.format(Locale.ROOT, "%.3f,%.3f,%.3f,%.3f,%.3f", s.mean, s.median, s.std, s.p95, s.p99))
            .append('\n')
    }
    summarySb.append(String.format(Locale.ROOT, "throughput_fps,%.2f,,,,\n", throughput))
    summarySb.append(String.format(Locale.ROOT, "memory_baseline_mb,%.1f,,,,\n", memBaselineMb))
    summarySb.append(String.format(Locale.ROOT, "memory_peak_mb,%.1f,,,,\n", memPeak))
    summarySb.append(String.format(Locale.ROOT, "memory_delta_mb,%.1f,,,,\n", memPeak - memBaselineMb))
    summarySb.append(String.format(Locale.ROOT, "memory_mean_frame_peak_mb,%.1f,,,,\n", memMean))

    return framesSb.toString() to summarySb.toString()
}

class MobileBatchProcessor(
    private val context: Context,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO
) {
    private val graphRuntime = Neo4jGraphRuntime(context)

    suspend fun runFeasibilityCheck(): Neo4jFeasibilityReport = graphRuntime.runFeasibilityCheck()

    suspend fun nextProfilingStartIndex(spec: BatchJobSpec): Int = withContext(dispatcher) {
        val rootOutputDirectory = DocumentFile.fromTreeUri(context, Uri.parse(spec.outputDirectoryUri))
            ?: return@withContext 1
        val pattern = Regex("^${Regex.escape(spec.modelVariant)}(\\d+)$")
        val maxExisting = rootOutputDirectory.listFiles()
            .filter { it.isDirectory }
            .mapNotNull { it.name?.let(pattern::matchEntire) }
            .mapNotNull { it.groupValues[1].toIntOrNull() }
            .maxOrNull() ?: 0
        maxExisting + 1
    }

    suspend fun process(
        spec: BatchJobSpec,
        profilingRun: Int? = null,
        onProgress: suspend (processed: Int, total: Int, message: String) -> Unit
    ): List<BatchJobResult> = withContext(dispatcher) {
        graphRuntime.initializeIfNeeded()

        val rootOutputDirectory = DocumentFile.fromTreeUri(context, Uri.parse(spec.outputDirectoryUri))
            ?: error("Invalid output directory URI.")

        val outputFolderName = spec.modelVariant + (profilingRun?.toString().orEmpty())
        val outputDirectory = rootOutputDirectory.findFile(outputFolderName)
            ?: rootOutputDirectory.createDirectory(outputFolderName)
            ?: error("Could not create output subfolder '$outputFolderName'.")

        val modelAssetPath = "pose_landmarker_${spec.modelVariant}.task"

        val results = mutableListOf<BatchJobResult>()
        val total = spec.inputUris.size

        spec.inputUris.forEachIndexed { index, uriString ->
            val inputUri = Uri.parse(uriString)
            val filename = inputUri.lastPathSegment ?: uriString
            onProgress(index, total, "[${index + 1}/$total] Starting: $filename")
            val result = runSingleVideo(inputUri, outputDirectory, spec.debugCsv, spec.profiling, modelAssetPath) { frameIndex ->
                if (frameIndex > 0 && frameIndex % 100 == 0)
                    onProgress(index, total, "[${index + 1}/$total] $filename — frame $frameIndex")
            }
            results += result
            val status = if (result.success) "OK" else "FAIL"
            val elapsed = "%.1fs".format(result.durationMs / 1000.0)
            onProgress(index + 1, total, "[$status] $filename (${elapsed}): ${result.errorMessage ?: result.outputSrtUri}")
        }

        // aggregate profiling CSVs across all videos
        if (spec.profiling) {
            writeAggregateProfiling(outputDirectory, results)
        }

        results
    }

    fun shutdown() {
        graphRuntime.shutdown()
    }

    private suspend fun runSingleVideo(
        inputUri: Uri,
        outputDirectory: DocumentFile,
        debugCsv: Boolean,
        profiling: Boolean,
        modelAssetPath: String = "pose_landmarker_heavy.task",
        onFrameProgress: suspend (frameIndex: Int) -> Unit = {}
    ): BatchJobResult {
        val startedAt = System.currentTimeMillis()
        return runCatching {
            Log.d(TAG, "resolving filename for $inputUri")
            val inputName = DocumentFile.fromSingleUri(context, inputUri)?.name
                ?: inputUri.lastPathSegment
                ?: error("Unable to resolve input filename.")
            val exercise = ExerciseType.fromFilename(inputName)
                ?: error("Could not infer exercise from filename: $inputName")
            Log.d(TAG, "exercise=$exercise  file=$inputName")

            val analyzer = GeometricAnalyzer()
            val worldSmoother = LandmarkSmoother(minCutoff = 0.1, beta = 20.0)
            val imageSmoother = LandmarkSmoother(minCutoff = 0.1, beta = 20.0)
            val correctionSystem = CorrectionSystem(displayDurationSeconds = 5.0)
            val assembler = SubtitleAssembler()
            val debugRows: StringBuilder? = if (debugCsv) StringBuilder(DEBUG_CSV_HEADER).append('\n') else null

            // profiling accumulators
            val profileFrames = if (profiling) mutableListOf<DoubleArray>() else null
            val memBaseline = if (profiling) processRssMb() else 0.0
            var loopWallStart = 0L
            var loopWallEnd = 0L
            var framesMeasured = 0

            Log.d(TAG, "creating MediaPipePoseLandmarker ($modelAssetPath)")
            MediaPipePoseLandmarker(context, modelAssetPath).use { poseLandmarker ->
                Log.d(TAG, "MediaPipePoseLandmarker ready, starting decode")
                VideoFrameDecoder(context).use { decoder ->
                    decoder.decode(inputUri) { bitmap, frameIndex, fps, captureNs ->
                        if (frameIndex == 0) Log.d(TAG, "first frame decoded fps=$fps")
                        if (frameIndex % 50 == 0) Log.d(TAG, "frame $frameIndex")
                        onFrameProgress(frameIndex)

                        val tFrameStart = System.nanoTime()
                        val timestampMs = ((frameIndex / fps) * 1000.0).toLong()

                        // pose inference
                        val tInferStart = System.nanoTime()
                        val poseFrame = poseLandmarker.detect(bitmap, timestampMs)
                        val tInferEnd = System.nanoTime()

                        if (poseFrame == null) return@decode

                        // smoothing
                        val tSmoothStart = System.nanoTime()
                        val smoothedFrame = poseFrame.copy(
                            worldLandmarks = worldSmoother.smoothLandmarks(poseFrame.worldLandmarks, timestampMs / 1000.0),
                            imageLandmarks = imageSmoother.smoothLandmarks(poseFrame.imageLandmarks, timestampMs / 1000.0)
                        )
                        val tSmoothEnd = System.nanoTime()

                        // geometric analysis
                        val tAnalysisStart = System.nanoTime()
                        val features = analyzer.analyze(smoothedFrame, timestampMs).copy(exercise = exercise.label)
                        val tAnalysisEnd = System.nanoTime()

                        // graph query
                        val tGraphStart = System.nanoTime()
                        val graphResult = graphRuntime.evaluatePose(features)
                        val tGraphEnd = System.nanoTime()

                        // correction logic
                        val tCorrStart = System.nanoTime()
                        val correction = correctionSystem.update(graphResult, timestampMs)
                        val tCorrEnd = System.nanoTime()

                        assembler.onCorrection(correction, timestampMs)

                        val tFrameEnd = System.nanoTime()

                        if (debugRows != null) {
                            debugRows.append(frameIndex).append(',').append(timestampMs)
                            DEBUG_LANDMARKS.forEach { (_, idx) ->
                                val lm = smoothedFrame.worldLandmarks[idx]
                                debugRows.append(',').append(fmt(lm.x))
                                    .append(',').append(fmt(lm.y))
                                    .append(',').append(fmt(lm.z))
                            }
                            debugRows.append(',').append(fmt(smoothedFrame.imageLandmarks[PoseLandmarkIndex.LEFT_HIP].y))
                                .append(',').append(fmt(smoothedFrame.imageLandmarks[PoseLandmarkIndex.LEFT_KNEE].y))
                            debugRows.append(',').append(fmt(features.kneeAngle))
                                .append(',').append(fmt(features.hipAngle))
                                .append(',').append(fmt(features.trunkFLean))
                                .append(',').append(fmt(features.kneeDistance))
                                .append(',').append(fmt(features.ankleDistance))
                                .append(',').append(fmt(features.wristFeetDistance))
                                .append(',').append(fmt(features.elbowHeadOffset))
                                .append(',').append(fmt(features.kneeVelocity))
                                .append(',').append(fmt(features.hipVelocity))
                            debugRows.append(',').append(csvField(graphResult?.currentStatus ?: ""))
                                .append(',').append(csvField(correction))
                            debugRows.append('\n')
                        }

                        if (profileFrames != null && frameIndex >= WARMUP_FRAMES) {
                            val framePrepMs = captureNs / 1_000_000.0
                            val infMs  = (tInferEnd - tInferStart) / 1_000_000.0
                            val smMs   = (tSmoothEnd - tSmoothStart) / 1_000_000.0
                            val anaMs  = (tAnalysisEnd - tAnalysisStart) / 1_000_000.0
                            val grMs   = (tGraphEnd - tGraphStart) / 1_000_000.0
                            val corMs  = (tCorrEnd - tCorrStart) / 1_000_000.0
                            val e2eMs  = framePrepMs + (tFrameEnd - tFrameStart) / 1_000_000.0
                            val rss    = processRssMb()

                            if (framesMeasured == 0) loopWallStart = tFrameStart
                            loopWallEnd = tFrameEnd
                            framesMeasured++

                            profileFrames.add(doubleArrayOf(framePrepMs, infMs, smMs, anaMs, grMs, corMs, e2eMs, rss))
                        }
                    }
                }
            }
            Log.d(TAG, "decode complete, writing SRT")

            val finalTimestampMs = VideoFrameDecoder(context).estimateVideoDurationMs(inputUri)
            val segments = assembler.finish(finalTimestampMs)
            val srtContent = SrtFormatter.format(segments)
            Log.d(TAG, "SRT has ${segments.size} segments")
            val outputUri = DocumentTreeSrtWriter(context).write(outputDirectory, inputName, srtContent)
            Log.d(TAG, "wrote SRT to $outputUri")

            if (debugRows != null) {
                val debugUri = DocumentTreeCsvWriter(context).write(
                    outputDirectory, inputName, ".debug.csv", debugRows.toString()
                )
                Log.d(TAG, "wrote debug CSV to $debugUri")
            }

            var framesUri: String? = null
            var summaryUri: String? = null
            if (profileFrames != null) {
                val (framesCsv, summaryCsv) = buildProfilingCsvs(profileFrames, memBaseline)
                val fUri = DocumentTreeCsvWriter(context).write(
                    outputDirectory, inputName, "_profiling_frames.csv", framesCsv
                )
                val sUri = DocumentTreeCsvWriter(context).write(
                    outputDirectory, inputName, "_profiling_summary.csv", summaryCsv
                )
                framesUri = fUri.toString()
                summaryUri = sUri.toString()
                Log.d(TAG, "wrote profiling CSVs: frames=$fUri summary=$sUri")
            }

            BatchJobResult(
                inputUri = inputUri.toString(),
                outputSrtUri = outputUri.toString(),
                success = true,
                durationMs = System.currentTimeMillis() - startedAt,
                profilingFramesCsvUri = framesUri,
                profilingSummaryCsvUri = summaryUri
            )
        }.getOrElse { error ->
            Log.e(TAG, "runSingleVideo failed", error)
            BatchJobResult(
                inputUri = inputUri.toString(),
                success = false,
                durationMs = System.currentTimeMillis() - startedAt,
                errorMessage = error.message ?: error::class.java.simpleName
            )
        }
    }

    private fun writeAggregateProfiling(outputDirectory: DocumentFile, results: List<BatchJobResult>) {
        // Collect per-metric mean values from each per-video summary CSV
        val aggregate = mutableMapOf<String, MutableList<Double>>()

        results.forEach { result ->
            val summaryUri = result.profilingSummaryCsvUri ?: return@forEach
            try {
                context.contentResolver.openInputStream(Uri.parse(summaryUri))
                    ?.bufferedReader(Charsets.UTF_8)
                    ?.use { reader ->
                        reader.readLine() // skip header
                        reader.forEachLine { line ->
                            val parts = line.split(",")
                            if (parts.size < 2) return@forEachLine
                            val metric = parts[0].trim()
                            val mean = parts[1].trim().toDoubleOrNull() ?: return@forEachLine
                            aggregate.getOrPut(metric) { mutableListOf() }.add(mean)
                        }
                    }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to read profiling summary $summaryUri: ${e.message}")
            }
        }

        if (aggregate.isEmpty()) return

        val sb = StringBuilder("metric,mean,median,std\n")
        aggregate.entries.sortedBy { it.key }.forEach { (metric, values) ->
            val s = stageStats(values)
            sb.append(metric).append(',')
                .append(String.format(Locale.ROOT, "%.3f,%.3f,%.3f", s.mean, s.median, s.std))
                .append('\n')
        }

        try {
            DocumentTreeCsvWriter(context).write(
                outputDirectory, "aggregate", "_profiling_summary.csv", sb.toString()
            )
            Log.d(TAG, "wrote aggregate_profiling_summary.csv")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to write aggregate profiling CSV: ${e.message}")
        }
    }
}
