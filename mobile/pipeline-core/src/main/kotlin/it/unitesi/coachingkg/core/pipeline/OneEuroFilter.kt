package it.unitesi.coachingkg.core.pipeline

import kotlin.math.PI
import kotlin.math.abs

class OneEuroFilter(
    private val minCutoff: Double = 1.0,
    private val beta: Double = 0.007,
    private val dCutoff: Double = 1.0
) {
    private var previousValue: Double? = null
    private var previousDerivative: Double? = null
    private var previousTimestamp: Double? = null

    operator fun invoke(value: Double, timestampSeconds: Double): Double {
        val prev = previousValue
        if (prev == null) {
            previousValue = value
            previousDerivative = 0.0
            previousTimestamp = timestampSeconds
            return value
        }

        var dt = timestampSeconds - (previousTimestamp ?: timestampSeconds)
        if (dt <= 0.0) {
            dt = 0.001
        }

        val derivative = (value - prev) / dt
        val derivativeAlpha = smoothingFactor(dt, dCutoff)
        val smoothedDerivative = exponentialSmoothing(
            derivativeAlpha,
            derivative,
            previousDerivative ?: 0.0
        )

        val cutoff = minCutoff + beta * abs(smoothedDerivative)
        val alpha = smoothingFactor(dt, cutoff)
        val smoothedValue = exponentialSmoothing(alpha, value, prev)

        previousValue = smoothedValue
        previousDerivative = smoothedDerivative
        previousTimestamp = timestampSeconds
        return smoothedValue
    }

    companion object {
        private fun smoothingFactor(dt: Double, cutoff: Double): Double {
            val tau = 1.0 / (2.0 * PI * cutoff)
            return 1.0 / (1.0 + tau / dt)
        }

        private fun exponentialSmoothing(alpha: Double, value: Double, previousValue: Double): Double {
            return alpha * value + (1.0 - alpha) * previousValue
        }
    }
}
