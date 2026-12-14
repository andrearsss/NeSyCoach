package it.unitesi.coachingkg.core.pipeline

import it.unitesi.coachingkg.core.model.PoseLandmark3D

class LandmarkSmoother(
    private val minCutoff: Double = 1.0,
    private val beta: Double = 0.007
) {
    private val filters = mutableMapOf<String, OneEuroFilter>()

    fun smoothLandmarks(landmarks: List<PoseLandmark3D>, timestampSeconds: Double): List<PoseLandmark3D> {
        return landmarks.mapIndexed { index, landmark ->
            val xFilter = filterFor("${index}_x")
            val yFilter = filterFor("${index}_y")
            val zFilter = filterFor("${index}_z")

            PoseLandmark3D(
                x = xFilter(landmark.x, timestampSeconds),
                y = yFilter(landmark.y, timestampSeconds),
                z = zFilter(landmark.z, timestampSeconds),
                visibility = landmark.visibility
            )
        }
    }

    fun reset() {
        filters.clear()
    }

    private fun filterFor(key: String): OneEuroFilter {
        return filters.getOrPut(key) {
            OneEuroFilter(minCutoff = minCutoff, beta = beta)
        }
    }
}
