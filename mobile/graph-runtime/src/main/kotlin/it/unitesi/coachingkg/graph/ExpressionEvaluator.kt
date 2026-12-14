package it.unitesi.coachingkg.graph

import kotlin.math.abs

internal object ExpressionEvaluator {
    // Matches: $varName op (number | true | false)  (number may be negative)
    private val SIMPLE_TERM = Regex("""^\$(\w+)\s*(<=|>=|<>|<|>|=)\s*(-?\d+\.?\d*|true|false)$""")
    // Matches: abs($varName) op number
    private val ABS_TERM = Regex("""^abs\(\$(\w+)\)\s*(<=|>=|<>|<|>|=)\s*(-?\d+\.?\d*)$""")
    // Matches a bare boolean literal expression, e.g. "true"
    private val BOOL_LITERAL = Regex("""^(true|false)$""")

    fun evaluate(expr: String, features: Map<String, Double?>): Boolean =
        expr.trim().split(" AND ").all { evaluateTerm(it.trim(), features) }

    private fun evaluateTerm(term: String, features: Map<String, Double?>): Boolean {
        BOOL_LITERAL.matchEntire(term)?.let { m ->
            return m.groupValues[1] == "true"
        }
        ABS_TERM.matchEntire(term)?.let { m ->
            val value = features[m.groupValues[1]] ?: return false
            return compare(abs(value), m.groupValues[2], m.groupValues[3].toDouble())
        }
        SIMPLE_TERM.matchEntire(term)?.let { m ->
            val value = features[m.groupValues[1]] ?: return false
            return compare(value, m.groupValues[2], toNumber(m.groupValues[3]))
        }
        return false
    }

    private fun toNumber(token: String): Double = when (token) {
        "true" -> 1.0
        "false" -> 0.0
        else -> token.toDouble()
    }

    private fun compare(lhs: Double, op: String, rhs: Double): Boolean = when (op) {
        "<" -> lhs < rhs
        ">" -> lhs > rhs
        "<=" -> lhs <= rhs
        ">=" -> lhs >= rhs
        "=" -> lhs == rhs
        "<>" -> lhs != rhs
        else -> false
    }
}
