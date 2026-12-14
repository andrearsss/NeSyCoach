package it.unitesi.coachingkg.graph

data class FeasibilityStep(
    val name: String,
    val success: Boolean,
    val detail: String
)

data class Neo4jFeasibilityReport(
    val success: Boolean,
    val steps: List<FeasibilityStep>,
    val message: String
)
