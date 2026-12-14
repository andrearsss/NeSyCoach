package it.unitesi.coachingkg.core.pipeline

import it.unitesi.coachingkg.core.model.CorrectionSegment

class SubtitleAssembler {
    private var subtitleIndex = 1
    private var currentCorrection = ""
    private var correctionStartTimeMs: Long? = null
    private val segments = mutableListOf<CorrectionSegment>()

    fun onCorrection(correctionText: String, timestampMs: Long) {
        if (correctionText == currentCorrection) {
            return
        }

        if (currentCorrection.isNotEmpty() && correctionStartTimeMs != null) {
            segments += CorrectionSegment(
                index = subtitleIndex++,
                startMs = correctionStartTimeMs!!,
                endMs = timestampMs,
                text = currentCorrection
            )
        }

        if (correctionText.isNotEmpty()) {
            correctionStartTimeMs = timestampMs
            currentCorrection = correctionText
        } else {
            correctionStartTimeMs = null
            currentCorrection = ""
        }
    }

    fun finish(finalTimestampMs: Long): List<CorrectionSegment> {
        if (currentCorrection.isNotEmpty() && correctionStartTimeMs != null) {
            segments += CorrectionSegment(
                index = subtitleIndex++,
                startMs = correctionStartTimeMs!!,
                endMs = finalTimestampMs,
                text = currentCorrection
            )
            currentCorrection = ""
            correctionStartTimeMs = null
        }
        return segments.toList()
    }
}
