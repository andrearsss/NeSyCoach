package it.unitesi.coachingkg.graph

import kotlinx.serialization.Serializable

@Serializable
data class KgGraph(val exercises: List<KgExercise>)

@Serializable
data class KgExercise(val label: String, val phases: List<KgPhase>)

@Serializable
data class KgPhase(val code: String, val expr: String, val checks: List<KgCheck>)

@Serializable
data class KgCheck(
    val errorCode: String,
    val errorDesc: String,
    val severity: Int,
    val expr: String,
    val correction: KgCorrection
)

@Serializable
data class KgCorrection(val code: String, val desc: String, val priority: Int)
