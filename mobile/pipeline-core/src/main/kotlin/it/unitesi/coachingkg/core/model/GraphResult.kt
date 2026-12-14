package it.unitesi.coachingkg.core.model

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class GraphCorrection(
    @SerialName("error")
    val error: String? = null,
    @SerialName("error_desc")
    val errorDescription: String? = null,
    @SerialName("severity")
    val severity: Int? = null,
    @SerialName("correction")
    val correction: String? = null,
    @SerialName("correction_desc")
    val correctionDescription: String? = null,
    @SerialName("priority")
    val priority: Int? = null
)

@Serializable
data class GraphResult(
    @SerialName("current_status")
    val currentStatus: String? = null,
    @SerialName("corrections_needed")
    val correctionsNeeded: List<GraphCorrection> = emptyList()
)
