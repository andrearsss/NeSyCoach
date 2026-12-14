package it.unitesi.coachingkg.mobile

import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class BatchSmokeInstrumentedTest {
    @Test
    fun graphFeasibilityProducesReport() = runBlocking {
        val processor = MobileBatchProcessor(ApplicationProvider.getApplicationContext())
        val report = processor.runFeasibilityCheck()
        processor.shutdown()

        assertTrue(report.message.isNotBlank())
    }
}
