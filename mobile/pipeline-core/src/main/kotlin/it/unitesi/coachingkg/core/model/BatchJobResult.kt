package it.unitesi.coachingkg.core.model

data class BatchJobResult(
    val inputUri: String,
    val outputSrtUri: String? = null,
    val success: Boolean,
    val durationMs: Long,
    val errorMessage: String? = null,
    val profilingFramesCsvUri: String? = null,
    val profilingSummaryCsvUri: String? = null
)
