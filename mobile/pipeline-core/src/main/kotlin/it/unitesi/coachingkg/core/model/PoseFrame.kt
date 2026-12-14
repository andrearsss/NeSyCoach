package it.unitesi.coachingkg.core.model

data class PoseFrame(
    val worldLandmarks: List<PoseLandmark3D>,
    val imageLandmarks: List<PoseLandmark3D>
)
