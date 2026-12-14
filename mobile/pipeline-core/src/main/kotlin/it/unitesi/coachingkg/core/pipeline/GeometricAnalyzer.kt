package it.unitesi.coachingkg.core.pipeline

import it.unitesi.coachingkg.core.model.FeatureVector
import it.unitesi.coachingkg.core.model.PoseFrame
import it.unitesi.coachingkg.core.model.PoseLandmark3D
import it.unitesi.coachingkg.core.model.PoseLandmarkIndex
import it.unitesi.coachingkg.core.util.roundHalfEven
import kotlin.math.acos
import kotlin.math.pow
import kotlin.math.sqrt

class GeometricAnalyzer {
    private val previousNormalizedY = mutableMapOf<Int, Double>()
    private var previousTimestampMs: Long? = null
    private val emaVelocities = mutableMapOf<Int, Double>()
    private val emaAlpha = 0.3

    // Punch detection (bsquat): rising-edge elbow extension per arm + 2s inactivity timer
    private val prevElbowAngle = mutableMapOf<String, Double>()
    private var lastPunchMs: Long? = null
    private val punchExtAngle = 120.0
    private val punchWindowMs = 2000.0

    fun reset() {
        previousNormalizedY.clear()
        previousTimestampMs = null
        emaVelocities.clear()
        prevElbowAngle.clear()
        lastPunchMs = null
    }

    fun analyze(frame: PoseFrame, timestampMs: Long): FeatureVector {
        val world = frame.worldLandmarks
        val image = frame.imageLandmarks
        if (world.isEmpty() || image.isEmpty()) {
            return FeatureVector()
        }

        val lShoulderW = vec(world, PoseLandmarkIndex.LEFT_SHOULDER)
        val lHipW = vec(world, PoseLandmarkIndex.LEFT_HIP)
        val lKneeW = vec(world, PoseLandmarkIndex.LEFT_KNEE)
        val lAnkleW = vec(world, PoseLandmarkIndex.LEFT_ANKLE)
        val lWristW = vec(world, PoseLandmarkIndex.LEFT_WRIST)
        val lFootW = vec(world, PoseLandmarkIndex.LEFT_FOOT_INDEX)
        val lElbowW = vec(world, PoseLandmarkIndex.LEFT_ELBOW)
        val noseW = vec(world, PoseLandmarkIndex.NOSE)

        val rShoulderW = vec(world, PoseLandmarkIndex.RIGHT_SHOULDER)
        val rHipW = vec(world, PoseLandmarkIndex.RIGHT_HIP)
        val rKneeW = vec(world, PoseLandmarkIndex.RIGHT_KNEE)
        val rAnkleW = vec(world, PoseLandmarkIndex.RIGHT_ANKLE)
        val rElbowW = vec(world, PoseLandmarkIndex.RIGHT_ELBOW)
        val rWristW = vec(world, PoseLandmarkIndex.RIGHT_WRIST)

        val midShoulderW = midpoint(lShoulderW, rShoulderW)
        val midHipW = midpoint(lHipW, rHipW)

        val kneeAngle = calculateAngle3d(lHipW, lKneeW, lAnkleW)
        val hipAngle = calculateAngle3d(lKneeW, lHipW, lShoulderW)
        val trunkLean = calculateTrunkForwardLean(midHipW, midShoulderW)
        val kneeDistance = roundHalfEven(distance(lKneeW, rKneeW), 4)
        val ankleDistance = roundHalfEven(distance(lAnkleW, rAnkleW), 4)
        val wristFeetDistance = roundHalfEven(kotlin.math.abs(lWristW[1] - lFootW[1]), 4)
        val elbowHeadOffset = roundHalfEven(lElbowW[2] - noseW[2], 4)

        // Horizontal (x-z plane) distance of left wrist from torso center - arms away from body (ajrope)
        val wristOffsetX = lWristW[0] - midShoulderW[0]
        val wristOffsetZ = lWristW[2] - midShoulderW[2]
        val wristBodyDistance = roundHalfEven(sqrt(wristOffsetX.pow(2) + wristOffsetZ.pow(2)), 4)

        // Vertical separation between left hip and left knee - knee raise height (hknees)
        val hipKneeVertical = roundHalfEven(kotlin.math.abs(lHipW[1] - lKneeW[1]), 4)

        // Vertical separation between left wrist and left hip - hands height (hknees)
        val wristHipVertical = roundHalfEven(kotlin.math.abs(lWristW[1] - lHipW[1]), 4)

        // Left shoulder-elbow-wrist angle - arm extension / punch (bsquat)
        val elbowAngle = calculateAngle3d(lShoulderW, lElbowW, lWristW)

        // 3D distance from left wrist to nose - hands behind head (sgators)
        val wristHeadDistance = roundHalfEven(distance(lWristW, noseW), 4)

        // Punch detection (bsquat): rising edge into extension on either arm resets a 2s timer
        val rElbowAngle = calculateAngle3d(rShoulderW, rElbowW, rWristW)
        var punched = false
        for ((side, angle) in listOf("L" to elbowAngle, "R" to rElbowAngle)) {
            val prev = prevElbowAngle[side]
            if (prev != null && prev < punchExtAngle && punchExtAngle <= angle) {
                punched = true
            }
            prevElbowAngle[side] = angle
        }
        if (lastPunchMs == null || punched) {
            lastPunchMs = timestampMs
        }
        val punchTimeout = (timestampMs - (lastPunchMs ?: timestampMs)) >= punchWindowMs.toLong()

        val lShoulderN = vec(image, PoseLandmarkIndex.LEFT_SHOULDER)
        val rShoulderN = vec(image, PoseLandmarkIndex.RIGHT_SHOULDER)
        val lHipN = vec(image, PoseLandmarkIndex.LEFT_HIP)
        val rHipN = vec(image, PoseLandmarkIndex.RIGHT_HIP)

        val midShoulderN = midpoint(lShoulderN, rShoulderN)
        val midHipN = midpoint(lHipN, rHipN)
        val torsoHeightWorld = distance(midShoulderW, midHipW)
        val torsoHeightNorm = distance(midShoulderN, midHipN)
        val scaleFactor = if (torsoHeightNorm > 0.0) torsoHeightWorld / torsoHeightNorm else 0.0

        val currentNormY = mapOf(
            PoseLandmarkIndex.LEFT_KNEE to image[PoseLandmarkIndex.LEFT_KNEE].y,
            PoseLandmarkIndex.LEFT_HIP to image[PoseLandmarkIndex.LEFT_HIP].y
        )

        val kneeVelocity = calculateScaledVelocity(
            currentNormY.getValue(PoseLandmarkIndex.LEFT_KNEE),
            PoseLandmarkIndex.LEFT_KNEE,
            timestampMs,
            scaleFactor
        )
        val hipVelocity = calculateScaledVelocity(
            currentNormY.getValue(PoseLandmarkIndex.LEFT_HIP),
            PoseLandmarkIndex.LEFT_HIP,
            timestampMs,
            scaleFactor
        )

        previousNormalizedY.clear()
        previousNormalizedY.putAll(currentNormY)
        previousTimestampMs = timestampMs

        return FeatureVector(
            kneeAngle = kneeAngle,
            hipAngle = hipAngle,
            trunkFLean = trunkLean,
            kneeVelocity = kneeVelocity,
            hipVelocity = hipVelocity,
            kneeDistance = kneeDistance,
            ankleDistance = ankleDistance,
            wristFeetDistance = wristFeetDistance,
            elbowHeadOffset = elbowHeadOffset,
            wristBodyDistance = wristBodyDistance,
            hipKneeVertical = hipKneeVertical,
            wristHipVertical = wristHipVertical,
            elbowAngle = elbowAngle,
            wristHeadDistance = wristHeadDistance,
            punchTimeout = punchTimeout
        )
    }

    private fun vec(landmarks: List<PoseLandmark3D>, index: Int): DoubleArray {
        val lm = landmarks[index]
        return doubleArrayOf(lm.x, lm.y, lm.z)
    }

    private fun midpoint(a: DoubleArray, b: DoubleArray): DoubleArray {
        return doubleArrayOf(
            (a[0] + b[0]) / 2.0,
            (a[1] + b[1]) / 2.0,
            (a[2] + b[2]) / 2.0
        )
    }

    private fun calculateAngle3d(a: DoubleArray, b: DoubleArray, c: DoubleArray): Double {
        val ba = subtract(a, b)
        val bc = subtract(c, b)
        val normBa = norm(ba)
        val normBc = norm(bc)
        if (normBa == 0.0 || normBc == 0.0) {
            return 0.0
        }

        val cosine = (dot(ba, bc) / (normBa * normBc)).coerceIn(-1.0, 1.0)
        return roundHalfEven(Math.toDegrees(acos(cosine)), 2)
    }

    private fun calculateTrunkForwardLean(hipCenter: DoubleArray, shoulderCenter: DoubleArray): Double {
        val spineVector = subtract(shoulderCenter, hipCenter)
        val vertical = doubleArrayOf(0.0, -1.0, 0.0)
        val normSpine = norm(spineVector)
        if (normSpine == 0.0) {
            return 0.0
        }

        val cosine = (dot(spineVector, vertical) / normSpine).coerceIn(-1.0, 1.0)
        return roundHalfEven(Math.toDegrees(acos(cosine)), 2)
    }

    private fun calculateScaledVelocity(
        currentYNorm: Double,
        jointIndex: Int,
        currentTimeMs: Long,
        scaleFactor: Double
    ): Double {
        val previousTimestamp = previousTimestampMs
        val previousYNorm = previousNormalizedY[jointIndex]
        if (previousTimestamp == null || previousYNorm == null) {
            return 0.0
        }

        val dt = (currentTimeMs - previousTimestamp) / 1000.0
        if (dt <= 0.0) {
            return emaVelocities[jointIndex] ?: 0.0
        }

        val dyNorm = currentYNorm - previousYNorm
        val dyMeters = dyNorm * scaleFactor
        val rawVelocity = -dyMeters / dt

        val smoothed = if (emaVelocities.containsKey(jointIndex)) {
            emaAlpha * rawVelocity + (1 - emaAlpha) * (emaVelocities[jointIndex] ?: 0.0)
        } else {
            rawVelocity
        }

        emaVelocities[jointIndex] = smoothed
        return roundHalfEven(smoothed, 5)
    }

    private fun subtract(a: DoubleArray, b: DoubleArray): DoubleArray {
        return doubleArrayOf(a[0] - b[0], a[1] - b[1], a[2] - b[2])
    }

    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    private fun norm(a: DoubleArray): Double {
        return sqrt(a[0].pow(2) + a[1].pow(2) + a[2].pow(2))
    }

    private fun distance(a: DoubleArray, b: DoubleArray): Double {
        return norm(subtract(a, b))
    }
}
