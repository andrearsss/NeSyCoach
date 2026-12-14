package it.unitesi.coachingkg.core.pipeline

import it.unitesi.coachingkg.core.model.CorrectionSegment

object SrtFormatter {
    fun format(segments: List<CorrectionSegment>): String {
        return buildString {
            segments.forEach { segment ->
                append(segment.index)
                append('\n')
                append(formatTime(segment.startMs))
                append(" --> ")
                append(formatTime(segment.endMs))
                append('\n')
                append(segment.text)
                append("\n\n")
            }
        }
    }

    fun formatTime(milliseconds: Long): String {
        val hours = milliseconds / 3_600_000
        val minutes = (milliseconds % 3_600_000) / 60_000
        val seconds = (milliseconds % 60_000) / 1_000
        val millis = milliseconds % 1_000
        return "%02d:%02d:%02d,%03d".format(hours, minutes, seconds, millis)
    }
}
