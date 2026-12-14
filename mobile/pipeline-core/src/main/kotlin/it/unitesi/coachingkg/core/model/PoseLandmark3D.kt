package it.unitesi.coachingkg.core.model

data class PoseLandmark3D(
    val x: Double,
    val y: Double,
    val z: Double,
    val visibility: Double = 0.0
)
