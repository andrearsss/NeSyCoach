// --- CLEANUP ---
MATCH (n) DETACH DELETE n;

// ----------------- SQUAT ROOT NODE -----------------
CREATE (squat:Exercise {code:'Exercise', name:'Squat', label:'squat'})

// --- FORM ERRORS ---
CREATE (err_depth:FormError {code:'ERROR_POOR_DEPTH', desc:'Insufficient squat depth', severity:2})
CREATE (err_lean:FormError {code:'ERROR_FORWARD_LEAN', desc:'Torso leaning too far forward', severity:1})
CREATE (err_knees_in:FormError {code:'ERROR_KNEES_NARROW', desc:'Knees collapsing inward (valgus)', severity:3})
CREATE (err_knees_out:FormError {code:'ERROR_KNEES_WIDE', desc:'Knees bowing outward too far (varus)', severity:3})
CREATE (err_ankle:FormError {code:'ERROR_ANKLES_NARROW', desc:'Stance too narrow', severity:3})

// --- CORRECTIONS ---
CREATE (cor_depth:Correction {code:'INCREASE_DEPTH', desc:'Your squats are too shallow, try to squat deeper!', priority:1})
CREATE (cor_torso:Correction {code:'MAINTAIN_TORSO_UPRIGHT', desc:'Keep chest up and spine aligned', priority:2})
CREATE (cor_knees_out:Correction {code:'DRIVE_KNEES_OUT', desc:'Your stance is too narrow, push knees further apart!', priority:1})
CREATE (cor_knees_in:Correction {code:'DRIVE_KNEES_IN', desc:'Your knees are too far apart, keep them a little closer', priority:2})
CREATE (cor_ankle:Correction {code:'WIDEN_STANCE', desc:'Your feet are too narrow, widen your stance!', priority:2})

// --- PHASES ---
CREATE (phase_desc:Phase {code:'DESCENDING', desc:'Squat descending phase'})
CREATE (phase_asc:Phase {code:'ASCENDING', desc:'Squat ascending phase'})
CREATE (phase_stand:Phase {code:'STANDING', desc:'Initial or terminal standing position'})
CREATE (phase_deep:Phase {code:'DEEP_SQUAT', desc:'The lowest point of the squat'})

// --- PHASE DETECTION ---

// Descending
CREATE (squat)-[:HAS_PHASE {
  expr: "$hip_velocity < -0.2",
  description: "Check descending state"
}]->(phase_desc)

// Ascending
CREATE (squat)-[:HAS_PHASE {
  expr: "$hip_velocity > 0.2",
  description: "Check ascending state"
}]->(phase_asc)

// Standing
CREATE (squat)-[:HAS_PHASE {
  expr: "abs($hip_velocity) <= 0.2 AND $hip_angle > 150",
  description: "Check standing state"
}]->(phase_stand)

// Deep squat
CREATE (squat)-[:HAS_PHASE {
  expr: "abs($hip_velocity) <= 0.2 AND $hip_angle <= 150",
  description: "Check deep phase"
}]->(phase_deep)

// --- CHECK RELATIONSHIPS ---

// DESCENDING
CREATE (phase_desc)-[:CHECK {
  expr: "$trunk_f_lean > 35",
  description: "Maintain upright torso during descent"
}]->(err_lean)

// DEEP_SQUAT
CREATE (phase_deep)-[:CHECK {
  expr: "$hip_angle > 100",
  description: "Not deep enough at the bottom"
}]->(err_depth)

// ALL PHASES - KNEE TRACKING

FOREACH (phase IN [phase_desc, phase_asc, phase_stand, phase_deep] | 
  CREATE (phase)-[:CHECK {
    expr: "$knee_distance < 0.2",
    description: "Detect knees collapsing inward"
  }]->(err_knees_in)
)

FOREACH (phase IN [phase_desc, phase_asc, phase_stand, phase_deep] | 
  CREATE (phase)-[:CHECK {
    expr: "$knee_distance > 0.50",
    description: "Detect knees bowing too far outward"
  }]->(err_knees_out)
)

FOREACH (phase IN [phase_desc, phase_asc, phase_stand, phase_deep] | 
  CREATE (phase)-[:CHECK {
    expr: "$ankle_distance < 0.35",
    description: "Stance too narrow"
  }]->(err_ankle)
)

// --- MAPPING ERROR -> CORRECTION ---

CREATE (err_lean)-[:REQUIRES_CORRECTION]->(cor_torso)
CREATE (err_depth)-[:REQUIRES_CORRECTION]->(cor_depth)
CREATE (err_knees_in)-[:REQUIRES_CORRECTION]->(cor_knees_out)
CREATE (err_knees_out)-[:REQUIRES_CORRECTION]->(cor_knees_in)
CREATE (err_ankle)-[:REQUIRES_CORRECTION]->(cor_ankle)






// ----------------- TOE TOUCHERS ROOT NODE -----------------
CREATE (tt:Exercise {code:'Exercise', name:'Toe Touchers', label:'ttouchers'})

// --- FORM ERRORS ---
CREATE (err_bent_knees:FormError {code:'ERROR_BENT_KNEES', desc:'Knees bending during stretch', severity:1})
CREATE (err_knees_wide:FormError {code:'ERROR_KNEE_FAR', desc:'Knees and feet too further apart', severity:2})
CREATE (err_wrist_toe:FormError {code:'ERROR_TOUCH_TOES', desc:'Not touching toes', severity:3})

// --- CORRECTIONS ---
CREATE (cor_lock_knees:Correction {code:'LOCK_KNEES_SOFTLY', desc:'Keep your legs straight!', priority:2})
CREATE (cor_knees_close:Correction {code:'KNEES_CLOSER', desc:'Keep your knees and feet closer together', priority:3})
CREATE (cor_wrist_toe:Correction {code:'TOUCH_TOES', desc:'Stretch further and try to touch your toes!', priority:3})

// --- PHASES ---
CREATE (phase_tt_stand:Phase {code:'STANDING', desc:'Lowering hands toward feet'})
CREATE (phase_tt_stretch:Phase {code:'STRETCH_HOLD', desc:'The bottom of the movement'})

// --- PHASE DETECTION ---

// Standing
CREATE (tt)-[:HAS_PHASE {
  expr: "$trunk_f_lean < 50",
  description: "Check standing state"
}]->(phase_tt_stand)

// Stretch Hold (Bottom)
CREATE (tt)-[:HAS_PHASE {
  expr: "$trunk_f_lean >= 50",
  description: "Check bottom stretch phase"
}]->(phase_tt_stretch)

// --- CHECK RELATIONSHIPS ---

// Bent Knees
CREATE (phase_tt_stretch)-[:CHECK {
  expr: "$knee_angle < 100",
  description: "Detect knees bending"
}]->(err_bent_knees)

// Touch toes
CREATE (phase_tt_stretch)-[:CHECK {
  expr: "$wrist_feet_distance > 0.35",
  description: "Not touching toes"
}]->(err_wrist_toe)

// All Phases - Knees too far
FOREACH (phase IN [phase_tt_stand, phase_tt_stretch] | 
  CREATE (phase)-[:CHECK {
    expr: "$ankle_distance > 0.45",
    description: "Detect ankles too far apart"
  }]->(err_knees_wide)
)

// --- MAPPING ERROR -> CORRECTION ---

CREATE (err_bent_knees)-[:REQUIRES_CORRECTION]->(cor_lock_knees)
CREATE (err_knees_wide)-[:REQUIRES_CORRECTION]->(cor_knees_close)
CREATE (err_wrist_toe)-[:REQUIRES_CORRECTION]->(cor_wrist_toe)





// ----------------- GOOD MORNINGS ROOT NODE -----------------
CREATE (gm:Exercise {code:'Exercise', name:'Good Mornings', label:'gmornings'})

// --- FORM ERRORS ---
CREATE (err_gm_depth:FormError {code:'ERROR_GM_POOR_DEPTH', desc:'Insufficient hip hinge depth', severity:3})
CREATE (err_gm_bent_knees:FormError {code:'ERROR_GM_BENT_KNEES', desc:'Knees bending too much during hinge', severity:2})
CREATE (err_gm_wide_stance:FormError {code:'ERROR_GM_WIDE_STANCE', desc:'Stance too wide', severity:2})
CREATE (err_gm_elbows_fwd:FormError {code:'ERROR_GM_ELBOWS_FORWARD', desc:'Elbows not positioned behind the head', severity:2})

// --- CORRECTIONS ---
CREATE (cor_gm_depth:Correction {code:'GM_INCREASE_DEPTH', desc:'Keep your back straight and bend lower, hinging at the hips', priority:1})
CREATE (cor_gm_soft_knees:Correction {code:'GM_SOFT_KNEES', desc:'Keep a slight bend in the knees, but do not squat down!', priority:2})
CREATE (cor_gm_narrow_stance:Correction {code:'GM_NARROW_STANCE', desc:'Bring your feet closer together, about hip-width apart!', priority:3})
CREATE (cor_gm_elbows_back:Correction {code:'GM_ELBOWS_BACK', desc:'Pull your elbows back behind your head and keep them wide and straight', priority:3})

// --- PHASES ---
CREATE (phase_gm_stand:Phase {code:'STANDING', desc:'Initial or terminal standing position'})
CREATE (phase_gm_bottom:Phase {code:'BOTTOM', desc:'The lowest point of the hip hinge'})

// --- PHASE DETECTION ---

// Standing
CREATE (gm)-[:HAS_PHASE {
  expr: "$trunk_f_lean <= 10",
  description: "Check standing state"
}]->(phase_gm_stand)

// Bottom
CREATE (gm)-[:HAS_PHASE {
  expr: "$trunk_f_lean > 10",
  description: "Check bottom hinge phase"
}]->(phase_gm_bottom)

// --- CHECK RELATIONSHIPS ---

// STANDING
CREATE (phase_gm_stand)-[:CHECK {
  expr: "$elbow_head_offset > 0.2",
  description: "Detect elbows not behind the head"
}]->(err_gm_elbows_fwd)

// BOTTOM
CREATE (phase_gm_bottom)-[:CHECK {
  expr: "$trunk_f_lean < 65",
  description: "Not hinging deep enough"
}]->(err_gm_depth)


CREATE (phase_gm_bottom)-[:CHECK {
  expr: "$knee_angle < 110",
  description: "Detect excessive knee bend"
}]->(err_gm_bent_knees)

// ALL PHASES
FOREACH (phase IN [phase_gm_stand, phase_gm_bottom] |
  CREATE (phase)-[:CHECK {
    expr: "$ankle_distance > 0.55",
    description: "Detect stance too wide"
  }]->(err_gm_wide_stance)
)


// --- MAPPING ERROR -> CORRECTION ---

CREATE (err_gm_depth)-[:REQUIRES_CORRECTION]->(cor_gm_depth)
CREATE (err_gm_bent_knees)-[:REQUIRES_CORRECTION]->(cor_gm_soft_knees)
CREATE (err_gm_wide_stance)-[:REQUIRES_CORRECTION]->(cor_gm_narrow_stance)
CREATE (err_gm_elbows_fwd)-[:REQUIRES_CORRECTION]->(cor_gm_elbows_back)




// ----------------- AIR JUMP ROPE ROOT NODE -----------------
CREATE (aj:Exercise {code:'Exercise', name:'Air Jump Rope', label:'ajrope'})

// --- FORM ERRORS ---
CREATE (err_aj_arms_close:FormError {code:'ERROR_AJ_ARMS_CLOSE', desc:'Arms held too close to the body', severity:2})
CREATE (err_aj_back:FormError {code:'ERROR_AJ_BACK', desc:'Back not upright during skipping', severity:1})

// --- CORRECTIONS ---
CREATE (cor_aj_arms_out:Correction {code:'AJ_ARMS_OUT', desc:'Keep your arms further away from your body!', priority:1})
CREATE (cor_aj_back:Correction {code:'AJ_BACK_STRAIGHT', desc:'Keep your back straight!', priority:2})

// --- PHASES ---
CREATE (phase_aj_active:Phase {code:'ACTIVE', desc:'Skipping motion'})

// --- PHASE DETECTION ---
CREATE (aj)-[:HAS_PHASE {
  expr: "true",
  description: "Single active phase"
}]->(phase_aj_active)

// --- CHECK RELATIONSHIPS ---

CREATE (phase_aj_active)-[:CHECK {
  expr: "$wrist_body_distance < 0.15",
  description: "Detect arms held too close to the body"
}]->(err_aj_arms_close)

CREATE (phase_aj_active)-[:CHECK {
  expr: "$trunk_f_lean > 20",
  description: "Detect torso not upright"
}]->(err_aj_back)

// --- MAPPING ERROR -> CORRECTION ---
CREATE (err_aj_arms_close)-[:REQUIRES_CORRECTION]->(cor_aj_arms_out)
CREATE (err_aj_back)-[:REQUIRES_CORRECTION]->(cor_aj_back)




// ----------------- HIGH KNEES ROOT NODE -----------------
CREATE (hk:Exercise {code:'Exercise', name:'High Knees', label:'hknees'})

// --- FORM ERRORS ---
CREATE (err_hk_low_knee:FormError {code:'ERROR_HK_LOW_KNEE', desc:'Knee not raised high enough', severity:3})
CREATE (err_hk_hands:FormError {code:'ERROR_HK_HANDS', desc:'Hands hanging too low', severity:1})

// --- CORRECTIONS ---
CREATE (cor_hk_knees_up:Correction {code:'HK_KNEES_UP', desc:'Get those knees higher, up to waist height!', priority:1})
CREATE (cor_hk_hands_up:Correction {code:'HK_HANDS_UP', desc:'Keep your hands up in front of you!', priority:2})

// --- PHASES ---
CREATE (phase_hk_down:Phase {code:'DOWN', desc:'Leg down / planted'})
CREATE (phase_hk_up:Phase {code:'KNEE_UP', desc:'Knee raised'})

// --- PHASE DETECTION ---

CREATE (hk)-[:HAS_PHASE {
  expr: "$hip_angle >= 140",
  description: "Check leg down state"
}]->(phase_hk_down)

CREATE (hk)-[:HAS_PHASE {
  expr: "$hip_angle < 140",
  description: "Check knee raised state"
}]->(phase_hk_up)

// --- CHECK RELATIONSHIPS ---

CREATE (phase_hk_up)-[:CHECK {
  expr: "$hip_knee_vertical > 0.20",
  description: "Detect knee not raised to waist height"
}]->(err_hk_low_knee)

// ALL PHASES
FOREACH (phase IN [phase_hk_down, phase_hk_up] |
  CREATE (phase)-[:CHECK {
    expr: "$wrist_hip_vertical > 0.25",
    description: "Detect hands hanging too low"
  }]->(err_hk_hands)
)

// --- MAPPING ERROR -> CORRECTION ---
CREATE (err_hk_low_knee)-[:REQUIRES_CORRECTION]->(cor_hk_knees_up)
CREATE (err_hk_hands)-[:REQUIRES_CORRECTION]->(cor_hk_hands_up)




// ----------------- BOXER SQUAT ROOT NODE -----------------
CREATE (bs:Exercise {code:'Exercise', name:'Boxer Squat', label:'bsquat'})

// --- FORM ERRORS ---
CREATE (err_bs_depth:FormError {code:'ERROR_BS_POOR_DEPTH', desc:'Insufficient squat depth', severity:2})
CREATE (err_bs_too_deep:FormError {code:'ERROR_BS_TOO_DEEP', desc:'Squatting too deep', severity:1})
CREATE (err_bs_no_punch:FormError {code:'ERROR_BS_NO_PUNCH', desc:'Arm not extended into a punch at the top', severity:2})
CREATE (err_bs_lean:FormError {code:'ERROR_BS_FORWARD_LEAN', desc:'Torso leaning too far forward during the squat', severity:2})

// --- CORRECTIONS ---
CREATE (cor_bs_depth:Correction {code:'BS_INCREASE_DEPTH', desc:'Squat deeper, thighs parallel to the floor!', priority:1})
CREATE (cor_bs_too_deep:Correction {code:'BS_LESS_DEPTH', desc:'No need to go that low, keep it a controlled squat.', priority:3})
CREATE (cor_bs_punch:Correction {code:'BS_PUNCH', desc:'Punch it out at the top of the squat!', priority:2})
CREATE (cor_bs_torso:Correction {code:'BS_TORSO_UPRIGHT', desc:'Keep your chest up and back straight!', priority:2})

// --- PHASES --- (mirror the squat model; PUNCH_TIMEOUT is a flag-driven override)
CREATE (phase_bs_desc:Phase {code:'DESCENDING', desc:'Squat descending phase'})
CREATE (phase_bs_asc:Phase {code:'ASCENDING', desc:'Squat ascending phase'})
CREATE (phase_bs_stand:Phase {code:'STANDING', desc:'Top of the squat / punching position'})
CREATE (phase_bs_deep:Phase {code:'DEEP_SQUAT', desc:'The lowest point of the squat'})
CREATE (phase_bs_punch:Phase {code:'PUNCH_TIMEOUT', desc:'No punch detected within the time window'})

// --- PHASE DETECTION ---
// punch_timeout flag takes priority

// Punch timeout (missing punches)
CREATE (bs)-[:HAS_PHASE {
  expr: "$punch_timeout = true",
  description: "No punch detected within the time window"
}]->(phase_bs_punch)

// Descending
CREATE (bs)-[:HAS_PHASE {
  expr: "$punch_timeout <> true AND $hip_velocity < -0.2",
  description: "Check descending state"
}]->(phase_bs_desc)

// Ascending
CREATE (bs)-[:HAS_PHASE {
  expr: "$punch_timeout <> true AND $hip_velocity > 0.2",
  description: "Check ascending state"
}]->(phase_bs_asc)

// Standing (top / punching position)
CREATE (bs)-[:HAS_PHASE {
  expr: "$punch_timeout <> true AND abs($hip_velocity) <= 0.2 AND $hip_angle > 150",
  description: "Check standing / punch state"
}]->(phase_bs_stand)

// Deep squat (bottom)
CREATE (bs)-[:HAS_PHASE {
  expr: "$punch_timeout <> true AND abs($hip_velocity) <= 0.2 AND $hip_angle <= 150",
  description: "Check deep squat state"
}]->(phase_bs_deep)

// --- CHECK RELATIONSHIPS ---

// DEEP_SQUAT
CREATE (phase_bs_deep)-[:CHECK {
  expr: "$hip_angle > 110",
  description: "Not deep enough at the bottom"
}]->(err_bs_depth)

CREATE (phase_bs_deep)-[:CHECK {
  expr: "$hip_angle < 70",
  description: "Squatting too deep"
}]->(err_bs_too_deep)

// DESCENDING + ASCENDING + DEEP_SQUAT
FOREACH (phase IN [phase_bs_desc, phase_bs_asc, phase_bs_deep] |
  CREATE (phase)-[:CHECK {
    expr: "$trunk_f_lean > 45",
    description: "Maintain upright torso during the squat"
  }]->(err_bs_lean)
)

// PUNCH_TIMEOUT
CREATE (phase_bs_punch)-[:CHECK {
  expr: "true",
  description: "Remind to punch at the top of the squat"
}]->(err_bs_no_punch)

// --- MAPPING ERROR -> CORRECTION ---
CREATE (err_bs_depth)-[:REQUIRES_CORRECTION]->(cor_bs_depth)
CREATE (err_bs_too_deep)-[:REQUIRES_CORRECTION]->(cor_bs_too_deep)
CREATE (err_bs_no_punch)-[:REQUIRES_CORRECTION]->(cor_bs_punch)
CREATE (err_bs_lean)-[:REQUIRES_CORRECTION]->(cor_bs_torso)




// ----------------- SEATED GATORS ROOT NODE -----------------
CREATE (sg:Exercise {code:'Exercise', name:'Gators', label:'sgators'})

// --- FORM ERRORS ---
CREATE (err_sg_hands_head:FormError {code:'ERROR_SG_HANDS_HEAD', desc:'Hands not kept behind the head', severity:2})
CREATE (err_sg_chest:FormError {code:'ERROR_SG_CHEST', desc:'Chest not kept up', severity:1})

// --- CORRECTIONS ---
CREATE (cor_sg_hands_head:Correction {code:'SG_HANDS_HEAD', desc:'Keep your hands behind your head!', priority:1})
CREATE (cor_sg_chest:Correction {code:'SG_CHEST_UP', desc:'Keep your chest up!', priority:2})

// --- PHASES ---
CREATE (phase_sg_active:Phase {code:'ACTIVE', desc:'Gator motion'})

// --- PHASE DETECTION ---
CREATE (sg)-[:HAS_PHASE {
  expr: "true",
  description: "Single active phase"
}]->(phase_sg_active)

// --- CHECK RELATIONSHIPS ---

CREATE (phase_sg_active)-[:CHECK {
  expr: "$wrist_head_distance > 0.35",
  description: "Detect hands not behind the head"
}]->(err_sg_hands_head)

CREATE (phase_sg_active)-[:CHECK {
  expr: "$trunk_f_lean > 20",
  description: "Detect chest not kept up"
}]->(err_sg_chest)

// --- MAPPING ERROR -> CORRECTION ---
CREATE (err_sg_hands_head)-[:REQUIRES_CORRECTION]->(cor_sg_hands_head)
CREATE (err_sg_chest)-[:REQUIRES_CORRECTION]->(cor_sg_chest)