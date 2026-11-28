"""Pretraining task IDs and held-out adaptation tasks for Bisk, DMC and MyoSuite."""

# Vanilla Bisk fall/timeout rules. PoleBalance exposes its native balance reward.
BISK_VARIANTS = {
    "go-to-targets": "GoToTargetsShaped",
    "go-to-sphere": "GoToSphereShaped",
    "hurdles": "HurdlesShaped",
    "limbo": "LimboShaped",
    "hurdles-limbo": "HurdlesLimboShaped",
    "gaps": "GapsShaped",
    "stairs": "StairsShaped",
    "stairs-cont": "StairsContShaped",
    "goal-wall": "GoalWallShaped",
    "velocity-control": "VelocityControlShaped",
    "run-dir": "RunDirShaped",
    "pole-balance": "PoleBalance",
}

BISK_HOLDOUTS = {
    "humanoid": ("gaps", "pole-balance"),
    "walker": ("gaps", "goal-wall"),
}

# Preserve the original five embedding indices. Each subsequent body/skill
# pair gets its own embedding, even when another body trains on the same skill.
PRETRAIN_TASKS = [
    "humanoid-stand", "humanoid-walk", "myo-pose", "myo-reach", "myo-obj-hold",
    *(
        f"bisk-{body}-{skill}"
        for body, held_out in BISK_HOLDOUTS.items()
        for skill in BISK_VARIANTS if skill not in held_out
    ),
    "myo-pose-hard", "myo-reach-hard", "myo-obj-hold-hard",
    "myo-reorient-8", "myo-reorient-100",
    "myo-die-reorient-p1", "myo-die-reorient-p2",
    "myo-baoding-p1", "myo-baoding-p2",
]

HELD_OUT_TASKS = [
    *(f"bisk-{body}-{skill}" for body, skills in BISK_HOLDOUTS.items() for skill in skills),
    "humanoid-run", "myo-key-turn", "myo-pen-twirl",
]

# Each entry uses the 39-action hand. Keep all KeyTurn and PenTwirl variants
# out of pretraining so the held-out tasks represent unseen skills.
ADDITIONAL_MYOHAND_ENVS = {
    "myo-pose-digit-0": "myoHandPose0Fixed-v0",
    "myo-pose-digit-2": "myoHandPose2Fixed-v0",
    "myo-pose-digit-5": "myoHandPose5Fixed-v0",
    "myo-pose-digit-8": "myoHandPose8Fixed-v0",
    "myo-fatigue-reach-random": "myoFatiHandReachRandom-v0",
    "myo-fatigue-hold-random": "myoFatiHandObjHoldRandom-v0",
    "myo-fatigue-reorient-8": "myoFatiHandReorient8-v0",
    "myo-fatigue-die-p1": "myoFatiChallengeDieReorientP1-v0",
    "myo-fatigue-baoding-p1": "myoFatiChallengeBaodingP1-v1",
    "myo-sarcopenia-reach-random": "myoSarcHandReachRandom-v0",
    "myo-sarcopenia-hold-random": "myoSarcHandObjHoldRandom-v0",
    "myo-sarcopenia-reorient-8": "myoSarcHandReorient8-v0",
    "myo-sarcopenia-die-p1": "myoSarcChallengeDieReorientP1-v0",
    "myo-sarcopenia-baoding-p1": "myoSarcChallengeBaodingP1-v1",
    "myo-tendon-transfer-hold-random": "myoReafHandObjHoldRandom-v0",
    "myo-tendon-transfer-reach-random": "myoReafHandReachRandom-v0",
}

DOG_PRETRAIN_TASKS = ["dog-stand", "dog-walk", "dog-trot", "dog-run"]
EXPANDED_PRETRAIN_TASKS = [*PRETRAIN_TASKS, *DOG_PRETRAIN_TASKS, *ADDITIONAL_MYOHAND_ENVS]
EXPANDED_HELD_OUT_TASKS = [*HELD_OUT_TASKS, "myo-reorient-ood", "dog-fetch"]

# Relevant pretraining tasks for interpreting transfer. The keys are the ten
# unseen evaluation environments; only their source environments get training IDs.
ADAPTATION_SOURCES_50 = {
    "bisk-humanoid-gaps": ("bisk-humanoid-hurdles", "bisk-humanoid-stairs"),
    "bisk-humanoid-pole-balance": ("bisk-walker-pole-balance", "humanoid-stand"),
    "bisk-walker-gaps": ("bisk-walker-hurdles", "bisk-walker-stairs"),
    "bisk-walker-goal-wall": ("bisk-humanoid-goal-wall", "bisk-walker-go-to-targets"),
    "humanoid-run": ("humanoid-walk", "bisk-humanoid-velocity-control"),
    "dog-trot": ("dog-walk", "dog-run"),
    "myo-key-turn": ("myo-obj-hold", "myo-die-reorient-p1"),
    "myo-pen-twirl": ("myo-baoding-p1", "myo-reorient-100"),
    "myo-reorient-ood": ("myo-reorient-8", "myo-reorient-100"),
    "myo-fatigue-hold-random": ("myo-obj-hold-hard", "myo-fatigue-reach-random"),
}

# Keep the first 34 embedding indices. Use two representative fixed digit poses
# and retain Baoding under healthy and fatigued conditions.
_OMITTED_MYOHAND_50 = {"myo-pose-digit-2", "myo-pose-digit-8", "myo-sarcopenia-baoding-p1"}
PRETRAIN_TASKS_50 = [
    *PRETRAIN_TASKS,
    "dog-stand", "dog-walk", "dog-fetch", "dog-run",
    *(task for task in ADDITIONAL_MYOHAND_ENVS
      if task not in _OMITTED_MYOHAND_50 and task not in ADAPTATION_SOURCES_50),
]

# MyoBase 2.5 registers each combination as a distinct Gym environment.
_MUSCLE_PREFIXES = {"": "myo", "fatigue-": "myoFati", "sarcopenia-": "myoSarc"}


def _limb_envs(body, native_skills, conditions):
    return {
        f"myo-{body}-{condition}{skill}-{target.lower()}": f"{prefix}{native_skill}{target}-v0"
        for condition, prefix in conditions.items()
        for skill, native_skill in native_skills.items()
        for target in ("Fixed", "Random")
    }


_FINGER_SKILLS = {"pose": "FingerPose", "reach": "FingerReach"}
FINGER_ENVS = _limb_envs("finger", _FINGER_SKILLS, _MUSCLE_PREFIXES)
ELBOW_ENVS = _limb_envs("elbow", {"pose": "ElbowPose1D6M"}, _MUSCLE_PREFIXES)
MOTOR_FINGER_ENVS = _limb_envs("motor-finger", _FINGER_SKILLS, {"": "motor"})
EXO_ELBOW_ENVS = _limb_envs("elbow-exo", {"pose": "ElbowPose1D6MExo"}, _MUSCLE_PREFIXES)
LIMB_ENVS = {**FINGER_ENVS, **ELBOW_ENVS, **MOTOR_FINGER_ENVS, **EXO_ELBOW_ENVS}

ADAPTATION_SOURCES_64 = {
    **ADAPTATION_SOURCES_50,
    "myo-sarcopenia-die-p1": ("myo-die-reorient-p1", "myo-sarcopenia-reorient-8"),
    "myo-tendon-transfer-reach-random": ("myo-reach-hard", "myo-tendon-transfer-hold-random"),
    "myo-finger-reach-random": ("myo-finger-reach-fixed", "myo-finger-sarcopenia-reach-random"),
    "myo-elbow-pose-random": ("myo-elbow-pose-fixed", "myo-elbow-sarcopenia-pose-random"),
}

PRETRAIN_TASKS_64 = [
    task for task in (*PRETRAIN_TASKS_50, *FINGER_ENVS, *ELBOW_ENVS)
    if task not in ADAPTATION_SOURCES_64
]

# The final two evaluation slots each select one candidate at a later date.
RESERVED_ADAPTATION_SLOTS_64 = {
    "MotorFinger": tuple(MOTOR_FINGER_ENVS),
    "MyoElbow Exo": tuple(EXO_ELBOW_ENVS),
}
