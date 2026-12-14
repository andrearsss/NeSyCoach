package it.unitesi.coachingkg.core.model

enum class ExerciseType(val label: String) {
    SQUAT("squat"),
    TOE_TOUCHERS("ttouchers"),
    GOOD_MORNINGS("gmornings"),
    BOXER_SQUAT("bsquat"),
    HIGH_KNEES("hknees"),
    SEATED_GATORS("sgators"),
    AIR_JUMP_ROPE("ajrope");

    companion object {
        fun fromLabel(label: String): ExerciseType? = entries.firstOrNull { it.label == label }

        fun fromFilename(filename: String): ExerciseType? {
            val stem = filename.substringBeforeLast('.')
            val exercise = stem.substringAfter('-', missingDelimiterValue = "")
            return fromLabel(exercise)
        }
    }
}
