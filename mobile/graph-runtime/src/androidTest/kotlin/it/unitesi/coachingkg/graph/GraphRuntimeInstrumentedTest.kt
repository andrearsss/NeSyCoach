package it.unitesi.coachingkg.graph

import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import it.unitesi.coachingkg.core.model.FeatureVector
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class Neo4jFeasibilityInstrumentedTest {
    @Test
    fun feasibilityReportSucceeds() = runBlocking {
        val runtime = Neo4jGraphRuntime(ApplicationProvider.getApplicationContext())
        val report = runtime.runFeasibilityCheck()
        runtime.shutdown()

        assertTrue("Expected success but got: ${report.message}", report.success)
        assertTrue(report.steps.isNotEmpty())
    }

    @Test
    fun evaluatePoseReturnsSampleResult() = runBlocking {
        val runtime = Neo4jGraphRuntime(ApplicationProvider.getApplicationContext())
        runtime.initializeIfNeeded()
        val result = runtime.evaluatePose(Neo4jGraphRuntime.SAMPLE_FEATURE_VECTOR)
        runtime.shutdown()

        // SAMPLE_FEATURE_VECTOR is a squat with hip_velocity=-0.168 and hip_angle=129.6
        // → phase DESCENDING (hip_velocity < -0.2? No: -0.168 >= -0.2)
        // → phase ASCENDING (hip_velocity >= 0.2? No)
        // → phase STANDING (abs(-0.168)=0.168 <= 0.2 AND hip_angle=129.6 > 150? No)
        // → phase DEEP_SQUAT (abs(-0.168) <= 0.2 AND hip_angle=129.6 <= 150? Yes)
        assertTrue("Expected non-null result", result != null)
        assertTrue("Expected a phase code", result?.currentStatus?.isNotEmpty() == true)
    }

    @Test
    fun evaluatePoseHandlesAjropeBareTrueLiteralPhase() = runBlocking {
        val runtime = Neo4jGraphRuntime(ApplicationProvider.getApplicationContext())
        runtime.initializeIfNeeded()
        val result = runtime.evaluatePose(
            FeatureVector(
                trunkFLean = 25.0,
                wristBodyDistance = 0.05,
                exercise = "ajrope"
            )
        )
        runtime.shutdown()

        assertEquals("ACTIVE", result?.currentStatus)
        assertEquals(
            setOf("ERROR_AJ_ARMS_CLOSE", "ERROR_AJ_BACK"),
            result?.correctionsNeeded?.map { it.error }?.toSet()
        )
    }

    @Test
    fun evaluatePoseHandlesBsquatBooleanPunchTimeoutExpression() = runBlocking {
        val runtime = Neo4jGraphRuntime(ApplicationProvider.getApplicationContext())
        runtime.initializeIfNeeded()
        val result = runtime.evaluatePose(
            FeatureVector(
                hipAngle = 170.0,
                hipVelocity = 0.0,
                punchTimeout = true,
                exercise = "bsquat"
            )
        )
        runtime.shutdown()

        assertEquals("PUNCH_TIMEOUT", result?.currentStatus)
        assertEquals(listOf("ERROR_BS_NO_PUNCH"), result?.correctionsNeeded?.map { it.error })
    }
}
