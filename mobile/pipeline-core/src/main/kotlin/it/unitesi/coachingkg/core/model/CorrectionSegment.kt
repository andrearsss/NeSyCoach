package it.unitesi.coachingkg.core.model

data class CorrectionSegment(
    val index: Int,
    val startMs: Long,
    val endMs: Long,
    val text: String
)
