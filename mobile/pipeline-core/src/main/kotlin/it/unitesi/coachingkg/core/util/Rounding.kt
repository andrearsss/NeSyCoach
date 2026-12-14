package it.unitesi.coachingkg.core.util

import java.math.BigDecimal
import java.math.RoundingMode

fun roundHalfEven(value: Double, decimals: Int): Double {
    return BigDecimal.valueOf(value).setScale(decimals, RoundingMode.HALF_EVEN).toDouble()
}
