package it.unitesi.coachingkg.core.model

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class FeatureVector(
    @SerialName("knee_angle")
    val kneeAngle: Double? = null,
    @SerialName("hip_angle")
    val hipAngle: Double? = null,
    @SerialName("trunk_f_lean")
    val trunkFLean: Double? = null,
    @SerialName("knee_velocity")
    val kneeVelocity: Double = 0.0,
    @SerialName("hip_velocity")
    val hipVelocity: Double = 0.0,
    @SerialName("knee_distance")
    val kneeDistance: Double? = null,
    @SerialName("ankle_distance")
    val ankleDistance: Double? = null,
    @SerialName("wrist_feet_distance")
    val wristFeetDistance: Double? = null,
    @SerialName("elbow_head_offset")
    val elbowHeadOffset: Double? = null,
    @SerialName("wrist_body_distance")
    val wristBodyDistance: Double? = null,
    @SerialName("hip_knee_vertical")
    val hipKneeVertical: Double? = null,
    @SerialName("wrist_hip_vertical")
    val wristHipVertical: Double? = null,
    @SerialName("elbow_angle")
    val elbowAngle: Double? = null,
    @SerialName("wrist_head_distance")
    val wristHeadDistance: Double? = null,
    @SerialName("punch_timeout")
    val punchTimeout: Boolean? = null,
    @SerialName("exercise")
    val exercise: String? = null
)
