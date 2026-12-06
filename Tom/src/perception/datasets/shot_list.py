"""Ordered, repeatable shot list for the three-camera DUPLO collection desk."""

from dataclasses import dataclass

from .rig_dataset import BARE_PLATES, COLORS, GOALS, PLATE_BRICK


@dataclass(frozen=True)
class Shot:
    number: int
    key: str
    block: str
    color: str
    condition: str
    setup: str
    pose: str


def build_plan() -> tuple[Shot, ...]:
    """Build the operator's sequence while retaining the saved keys for each camera pose."""
    shots = []

    def add(old_number: int, block: str, color: str, condition: str, setup: str, pose: str) -> None:
        prefix = "duplo-v1"
        if condition == PLATE_BRICK:
            prefix = "duplo-plate-v1"
        elif old_number > 340:
            prefix = "duplo-v2"
        key = f"{prefix}-{old_number:03d}"
        shots.append(Shot(len(shots) + 1, key, block, color, condition, setup, pose))

    pickup = ("center", "left half", "right half", "far half")
    angles = ("square to Side", "angled slightly left", "angled slightly right")
    extra_setups = (
        ("near left quarter", "turned slightly toward Side"),
        ("far right quarter", "turned slightly away from Side"),
        ("near right quarter", "square to Side"),
        ("far left quarter", "angled left"),
        ("near edge", "angled right"),
        ("far edge", "square to Side"),
    )
    faces = ("top", "front", "right", "back", "left")
    for color_index, color in enumerate(COLORS):
        # Earlier guides split each color across two rounds, with 20 empty-gripper poses first.
        first_round = 21 + 80 * color_index
        second_round = 341 + 40 * color_index
        for condition, first_sets, first_slot, extra_slot in (
            ("Healthy", 12, first_round, second_round),
            ("Defective", 4, first_round + 60, second_round + 30),
        ):
            block = f"{color} · {condition}"
            brick = f"{condition.lower()} {color.lower()} brick"
            total_sets = GOALS[color, condition] // len(faces)
            for i in range(total_sets):
                if i < first_sets:
                    location = pickup[i % len(pickup)]
                    angle = angles[(i // 4 if condition == "Healthy" else i) % len(angles)]
                    slot = first_slot + i * len(faces)
                else:
                    location, angle = extra_setups[i - first_sets]
                    slot = extra_slot + (i - first_sets) * len(faces)
                top = (f"Place one {brick} on the {location} of the yellow plate, studs up, {angle}. "
                       "Open the jaws above it so Top can see the studs.")
                front = "Grip the same brick and lift it 12 cm above the yellow plate center. Show its front face to Side."
                if condition == "Defective":
                    top += " If one side is damaged, point it toward Side."
                for view, face in enumerate(faces):
                    setup = f"Set {i + 1} of {total_sets} · View {view + 1} of 5 · {face.capitalize()}"
                    if view == 0:
                        if i:
                            setup += f" · Use another {brick} if available."
                        pose = top
                    elif view == 1:
                        pose = front
                    else:
                        pose = (f"Turn the same brick a quarter-turn to show its {face} face to Side. "
                                "Regrasp if needed and hold it 12 cm above the plate center.")
                    add(slot + view, block, color, condition, setup, pose)

    empty_setups = (
        ("yellow plate center", "Move the empty arm home so the plates are fully visible."),
        ("left half of the yellow plate", "Bring the empty jaw tips just into the left edge of the Side view."),
    )
    for i, (place, last_pose) in enumerate(empty_setups):
        setup = f"Empty the gripper and clear all bricks from view. Work over the {place}."
        poses = (
            "Hold the open, empty jaws above this spot.",
            "Hold the closed, empty jaws above the same spot.",
            "Turn the open, empty jaws a quarter-turn and hold.",
            "Hold the half-open empty jaws at a diagonal.",
            last_pose,
        )
        for j, pose in enumerate(poses):
            add(1 + 5 * i + j, "Bare plates", "", BARE_PLATES, setup, pose)

    plate_setups = (
        ("Red", "center"), ("Blue", "left half"), ("White", "right half"),
        ("Yellow", "far half"), ("Red", "near edge"),
    )
    for i, (color, place) in enumerate(plate_setups):
        setup = f"Place one {color.lower()} brick on the {place} of the yellow plate. Keep the gripper empty and all other bricks out of view."
        poses = ("Hold the empty jaws open beside the brick. Keep the brick visible in Top.",
                 "Close the jaws on air beside the same brick. Leave it visible on the plate.")
        for j, pose in enumerate(poses):
            add(11 + 2 * i + j, "Brick on plate", color, PLATE_BRICK, setup, pose)

    return tuple(shots)


PLAN = build_plan()
BLOCKS = tuple(dict.fromkeys(s.block for s in PLAN))


def next_shot(done: set[str]) -> Shot | None:
    return next((shot for shot in PLAN if shot.key not in done), None)

