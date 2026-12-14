package it.unitesi.coachingkg.core.model

data class BatchJobSpec(
    val inputUris: List<String>,
    val outputDirectoryUri: String,
    val inferExerciseFromFilename: Boolean = true,
    val debugCsv: Boolean = false,
    val profiling: Boolean = false,
    val modelVariant: String = "heavy"
)
