package it.unitesi.coachingkg.core

import it.unitesi.coachingkg.core.model.CorrectionSegment
import it.unitesi.coachingkg.core.pipeline.SrtFormatter
import kotlin.test.Test
import kotlin.test.assertEquals

class SrtFormatterTest {
    @Test
    fun `formatter emits python-compatible timestamps`() {
        val srt = SrtFormatter.format(
            listOf(
                CorrectionSegment(1, 0, 2_345, "Keep chest up")
            )
        )

        assertEquals(
            "1\n00:00:00,000 --> 00:00:02,345\nKeep chest up\n\n",
            srt
        )
    }
}
