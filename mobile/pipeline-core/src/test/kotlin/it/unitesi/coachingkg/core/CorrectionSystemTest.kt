package it.unitesi.coachingkg.core

import it.unitesi.coachingkg.core.model.GraphCorrection
import it.unitesi.coachingkg.core.model.GraphResult
import it.unitesi.coachingkg.core.pipeline.CorrectionSystem
import kotlin.test.Test
import kotlin.test.assertEquals

class CorrectionSystemTest {
    @Test
    fun `corrections respect display duration and repetition suppression`() {
        val system = CorrectionSystem(displayDurationSeconds = 2.0)
        val result = GraphResult(
            currentStatus = "BOTTOM",
            correctionsNeeded = listOf(
                GraphCorrection(
                    correctionDescription = "Keep chest up",
                    severity = 3,
                    priority = 1
                )
            )
        )

        assertEquals("Keep chest up", system.update(result, 1_000))
        assertEquals("Keep chest up", system.update(result, 2_000))
        assertEquals("", system.update(result, 3_100))
    }
}
