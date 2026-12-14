package it.unitesi.coachingkg.graph

import android.content.Context
import it.unitesi.coachingkg.core.model.FeatureVector
import it.unitesi.coachingkg.core.model.GraphResult
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class Neo4jGraphRuntime(
    context: Context,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO
) {
    private val local = LocalKgRuntime(context, dispatcher)

    suspend fun runFeasibilityCheck(sample: FeatureVector = SAMPLE_FEATURE_VECTOR): Neo4jFeasibilityReport {
        return withContext(dispatcher) {
            runCatching {
                local.initializeIfNeeded()
                local.evaluatePose(sample)
            }.fold(
                onSuccess = { result ->
                    Neo4jFeasibilityReport(
                        success = true,
                        steps = listOf(
                            FeasibilityStep(
                                name = "local-kg-init",
                                success = true,
                                detail = "Knowledge graph loaded from bundled kg_data.json asset."
                            ),
                            FeasibilityStep(
                                name = "sample-evaluate",
                                success = true,
                                detail = "Sample vector evaluated: phase=${result.currentStatus}, corrections=${result.correctionsNeeded.size}"
                            )
                        ),
                        message = "Local KG runtime is operational. Embedded Neo4j replaced by bundled knowledge graph."
                    )
                },
                onFailure = { e ->
                    Neo4jFeasibilityReport(
                        success = false,
                        steps = listOf(
                            FeasibilityStep(
                                name = "local-kg-init",
                                success = false,
                                detail = e.message ?: "Unknown error during local KG initialization."
                            )
                        ),
                        message = "Local KG runtime failed: ${e.message}"
                    )
                }
            )
        }
    }

    suspend fun initializeIfNeeded() = local.initializeIfNeeded()

    suspend fun evaluatePose(featureVector: FeatureVector): GraphResult? = local.evaluatePose(featureVector)

    fun shutdown() = local.shutdown()

    companion object {
        val SAMPLE_FEATURE_VECTOR = FeatureVector(
            kneeAngle = 152.06,
            hipAngle = 129.59,
            trunkFLean = 3.5,
            kneeVelocity = -0.08841,
            hipVelocity = -0.16789,
            kneeDistance = 0.5508,
            ankleDistance = 0.6851,
            wristFeetDistance = 1.2,
            elbowHeadOffset = 0.1303,
            exercise = "squat"
        )
    }
}
