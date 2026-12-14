package it.unitesi.coachingkg.graph

import android.content.Context
import it.unitesi.coachingkg.core.model.FeatureVector
import it.unitesi.coachingkg.core.model.GraphCorrection
import it.unitesi.coachingkg.core.model.GraphResult
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json

internal class LocalKgRuntime(
    private val context: Context,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO
) {
    @Volatile private var graph: KgGraph? = null

    suspend fun initializeIfNeeded() = withContext(dispatcher) {
        if (graph != null) return@withContext
        val json = context.assets.open("kg_data.json").bufferedReader().readText()
        graph = Json.decodeFromString<KgGraph>(json)
    }

    suspend fun evaluatePose(featureVector: FeatureVector): GraphResult = withContext(dispatcher) {
        val g = checkNotNull(graph) { "LocalKgRuntime not initialized — call initializeIfNeeded() first" }
        val features = featureVector.toFeatureMap()
        val exercise = g.exercises.find { it.label == featureVector.exercise }
            ?: return@withContext GraphResult()

        val phase = exercise.phases.firstOrNull { ExpressionEvaluator.evaluate(it.expr, features) }

        val corrections = phase?.checks
            ?.filter { ExpressionEvaluator.evaluate(it.expr, features) }
            ?.map { check ->
                GraphCorrection(
                    error = check.errorCode,
                    errorDescription = check.errorDesc,
                    severity = check.severity,
                    correction = check.correction.code,
                    correctionDescription = check.correction.desc,
                    priority = check.correction.priority
                )
            } ?: emptyList()

        GraphResult(currentStatus = phase?.code, correctionsNeeded = corrections)
    }

    fun shutdown() = Unit
}

private fun FeatureVector.toFeatureMap(): Map<String, Double?> = mapOf(
    "knee_angle" to kneeAngle,
    "hip_angle" to hipAngle,
    "trunk_f_lean" to trunkFLean,
    "knee_velocity" to kneeVelocity,
    "hip_velocity" to hipVelocity,
    "knee_distance" to kneeDistance,
    "ankle_distance" to ankleDistance,
    "wrist_feet_distance" to wristFeetDistance,
    "elbow_head_offset" to elbowHeadOffset,
    "wrist_body_distance" to wristBodyDistance,
    "hip_knee_vertical" to hipKneeVertical,
    "wrist_hip_vertical" to wristHipVertical,
    "elbow_angle" to elbowAngle,
    "wrist_head_distance" to wristHeadDistance,
    "punch_timeout" to punchTimeout?.let { if (it) 1.0 else 0.0 }
)
