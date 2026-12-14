package it.unitesi.coachingkg.core

import it.unitesi.coachingkg.core.model.PoseFrame
import it.unitesi.coachingkg.core.model.PoseLandmark3D
import it.unitesi.coachingkg.core.model.PoseLandmarkIndex
import it.unitesi.coachingkg.core.pipeline.GeometricAnalyzer
import kotlin.test.Test
import kotlin.test.assertEquals

class GeometricAnalyzerTest {
    @Test
    fun `analyzer computes python-compatible core features`() {
        val analyzer = GeometricAnalyzer()
        val world = MutableList(33) { PoseLandmark3D(0.0, 0.0, 0.0) }
        val image = MutableList(33) { PoseLandmark3D(0.0, 0.0, 0.0) }

        world[PoseLandmarkIndex.LEFT_SHOULDER] = PoseLandmark3D(0.0, 0.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_SHOULDER] = PoseLandmark3D(0.2, 0.0, 0.0)
        world[PoseLandmarkIndex.LEFT_HIP] = PoseLandmark3D(0.0, 1.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_HIP] = PoseLandmark3D(0.2, 1.0, 0.0)
        world[PoseLandmarkIndex.LEFT_KNEE] = PoseLandmark3D(0.0, 2.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_KNEE] = PoseLandmark3D(0.2, 2.0, 0.0)
        world[PoseLandmarkIndex.LEFT_ANKLE] = PoseLandmark3D(0.0, 3.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_ANKLE] = PoseLandmark3D(0.2, 3.0, 0.0)
        world[PoseLandmarkIndex.LEFT_WRIST] = PoseLandmark3D(0.0, 1.2, 0.0)
        world[PoseLandmarkIndex.LEFT_FOOT_INDEX] = PoseLandmark3D(0.0, 3.4, 0.0)
        world[PoseLandmarkIndex.LEFT_ELBOW] = PoseLandmark3D(0.0, 0.5, 0.2)
        world[PoseLandmarkIndex.NOSE] = PoseLandmark3D(0.1, -0.3, 0.1)

        image[PoseLandmarkIndex.LEFT_SHOULDER] = PoseLandmark3D(0.4, 0.2, 0.0)
        image[PoseLandmarkIndex.RIGHT_SHOULDER] = PoseLandmark3D(0.6, 0.2, 0.0)
        image[PoseLandmarkIndex.LEFT_HIP] = PoseLandmark3D(0.4, 0.5, 0.0)
        image[PoseLandmarkIndex.RIGHT_HIP] = PoseLandmark3D(0.6, 0.5, 0.0)
        image[PoseLandmarkIndex.LEFT_KNEE] = PoseLandmark3D(0.4, 0.75, 0.0)
        image[PoseLandmarkIndex.RIGHT_KNEE] = PoseLandmark3D(0.6, 0.75, 0.0)
        image[PoseLandmarkIndex.LEFT_ANKLE] = PoseLandmark3D(0.4, 0.9, 0.0)
        image[PoseLandmarkIndex.RIGHT_ANKLE] = PoseLandmark3D(0.6, 0.9, 0.0)

        val initial = analyzer.analyze(PoseFrame(world, image), 0L)
        image[PoseLandmarkIndex.LEFT_HIP] = PoseLandmark3D(0.4, 0.45, 0.0)
        image[PoseLandmarkIndex.LEFT_KNEE] = PoseLandmark3D(0.4, 0.70, 0.0)
        val second = analyzer.analyze(PoseFrame(world, image), 100L)

        assertEquals(180.0, initial.kneeAngle!!, 1e-9)
        assertEquals(180.0, initial.hipAngle!!, 1e-9)
        assertEquals(0.0, initial.trunkFLean!!, 1e-9)
        assertEquals(0.2, initial.kneeDistance!!, 1e-9)
        assertEquals(0.2, initial.ankleDistance!!, 1e-9)
        assertEquals(2.2, initial.wristFeetDistance!!, 1e-9)
        assertEquals(0.1, initial.elbowHeadOffset!!, 1e-9)
        assertEquals(1.81818, second.kneeVelocity, 1e-5)
        assertEquals(1.81818, second.hipVelocity, 1e-5)
    }

    @Test
    fun `analyzer computes new exercise features and punch timeout`() {
        val analyzer = GeometricAnalyzer()
        val world = MutableList(33) { PoseLandmark3D(0.0, 0.0, 0.0) }
        val image = MutableList(33) { PoseLandmark3D(0.0, 0.0, 0.0) }

        world[PoseLandmarkIndex.LEFT_SHOULDER] = PoseLandmark3D(0.0, 0.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_SHOULDER] = PoseLandmark3D(0.2, 0.0, 0.0)
        world[PoseLandmarkIndex.LEFT_HIP] = PoseLandmark3D(0.0, 1.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_HIP] = PoseLandmark3D(0.2, 1.0, 0.0)
        world[PoseLandmarkIndex.LEFT_KNEE] = PoseLandmark3D(0.0, 2.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_KNEE] = PoseLandmark3D(0.2, 2.0, 0.0)
        world[PoseLandmarkIndex.LEFT_ANKLE] = PoseLandmark3D(0.0, 3.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_ANKLE] = PoseLandmark3D(0.2, 3.0, 0.0)
        world[PoseLandmarkIndex.LEFT_FOOT_INDEX] = PoseLandmark3D(0.0, 3.4, 0.0)
        world[PoseLandmarkIndex.LEFT_ELBOW] = PoseLandmark3D(0.0, -1.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_ELBOW] = PoseLandmark3D(0.2, -1.0, 0.0)
        world[PoseLandmarkIndex.RIGHT_WRIST] = PoseLandmark3D(1.2, -1.0, 0.0)
        world[PoseLandmarkIndex.NOSE] = PoseLandmark3D(0.1, -0.3, 0.1)

        image[PoseLandmarkIndex.LEFT_SHOULDER] = PoseLandmark3D(0.4, 0.2, 0.0)
        image[PoseLandmarkIndex.RIGHT_SHOULDER] = PoseLandmark3D(0.6, 0.2, 0.0)
        image[PoseLandmarkIndex.LEFT_HIP] = PoseLandmark3D(0.4, 0.5, 0.0)
        image[PoseLandmarkIndex.RIGHT_HIP] = PoseLandmark3D(0.6, 0.5, 0.0)

        // Frame 1: left arm bent (elbow angle 90deg, below the 120deg punch-extension threshold)
        world[PoseLandmarkIndex.LEFT_WRIST] = PoseLandmark3D(1.0, -1.0, 0.0)
        val bent = analyzer.analyze(PoseFrame(world, image), 0L)
        assertEquals(false, bent.punchTimeout)

        // Frame 2: left arm extended (elbow angle 180deg) - rising edge across the threshold = a punch
        world[PoseLandmarkIndex.LEFT_WRIST] = PoseLandmark3D(0.0, -2.0, 0.0)
        val extended = analyzer.analyze(PoseFrame(world, image), 100L)

        assertEquals(1.0, extended.hipKneeVertical!!, 1e-9)
        assertEquals(3.0, extended.wristHipVertical!!, 1e-9)
        assertEquals(0.1, extended.wristBodyDistance!!, 1e-9)
        assertEquals(180.0, extended.elbowAngle!!, 1e-9)
        assertEquals(1.705872, extended.wristHeadDistance!!, 1e-4)
        assertEquals(false, extended.punchTimeout)

        // Frame 3: 2.4s later, arm held extended (no new punch) - timeout window elapses
        val timedOut = analyzer.analyze(PoseFrame(world, image), 2500L)
        assertEquals(true, timedOut.punchTimeout)
    }
}
