"""Joint feedback freshness aligned with the existing teleop safety gateway."""
JOINT_MAX_AGE_S = 0.25
JOINT_MAX_AGE_NS = 250_000_000
JOINT_FEEDBACK_KEYS = frozenset(('left_arm', 'left_hand', 'right_arm', 'right_hand'))
JOINT_FEEDBACK_TOPICS = frozenset(
    topic for side in ('left', 'right')
    for topic in (f'/{side}/franka/joint_states', f'/sharpa/{side}/joint_states')
)
