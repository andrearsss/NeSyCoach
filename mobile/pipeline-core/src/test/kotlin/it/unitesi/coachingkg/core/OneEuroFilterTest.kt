package it.unitesi.coachingkg.core

import it.unitesi.coachingkg.core.pipeline.OneEuroFilter
import kotlin.test.Test
import kotlin.test.assertEquals

class OneEuroFilterTest {
    @Test
    fun `first sample passes through and later samples are smoothed`() {
        val filter = OneEuroFilter(minCutoff = 0.1, beta = 20.0)

        val first = filter(0.2, 0.0)
        val second = filter(0.6, 0.033)
        val third = filter(0.65, 0.066)

        assertEquals(0.2, first, 1e-9)
        assertEquals(0.5585627403, second, 1e-6)
        assertEquals(0.6409860380, third, 1e-6)
    }
}
