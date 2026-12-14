package it.unitesi.coachingkg.core.pipeline

import it.unitesi.coachingkg.core.model.GraphCorrection
import it.unitesi.coachingkg.core.model.GraphResult

class CorrectionSystem(
    displayDurationSeconds: Double = 2.0
) {
    private var currentText = ""
    private var lastNonEmptyText = ""
    private var lastUpdateTimeMs: Long? = null
    private val displayDurationMs = (displayDurationSeconds * 1000.0).toLong()

    fun reset() {
        currentText = ""
        lastNonEmptyText = ""
        lastUpdateTimeMs = null
    }

    fun update(graphResult: GraphResult?, currentTimeMs: Long?): String {
        if (currentTimeMs == null) {
            return currentText
        }

        val elapsed = if (lastUpdateTimeMs != null) {
            currentTimeMs - lastUpdateTimeMs!!
        } else {
            displayDurationMs
        }

        if (elapsed < displayDurationMs) {
            return currentText
        }

        val currentErrors = graphResult?.correctionsNeeded ?: emptyList()
        val correction = if (currentErrors.isEmpty()) {
            ""
        } else {
            currentErrors.sortedWith(
                compareByDescending<GraphCorrection> { it.severity ?: 0 }
                    .thenByDescending { it.priority ?: 0 }
            ).first().correctionDescription ?: "Correction needed"
        }

        if (correction.isNotEmpty()) {
            if (correction == lastNonEmptyText && elapsed < (displayDurationMs * 2.5)) {
                currentText = ""
            } else if (correction != currentText || correction == lastNonEmptyText) {
                currentText = correction
                lastNonEmptyText = correction
                lastUpdateTimeMs = currentTimeMs
            }
        } else {
            currentText = ""
        }

        return currentText
    }
}
