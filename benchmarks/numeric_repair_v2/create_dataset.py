"""Create a fresh synthetic numeric repair dataset.

Visible repair requirements and held-out oracles
are stored separately.
"""

import hashlib
import json
import textwrap

from pathlib import Path

ROOT = Path(__file__).resolve().parent

inputs = []
oracles = []


def cases(rows):

    return [
        {
            "args": list(args),
            "expected": expected,
        }
        for args, expected in rows
    ]


def function(name, params, body):

    return (
        f"def {name}({params}):\n"
        + textwrap.indent(body.strip(), "    ")
        + "\n"
    )


def add(
    task_id,
    category,
    name,
    params,
    original,
    reference,
    requirement,
    visible,
    heldout,
    kind="repair",
):

    assert len(visible) == len(heldout) == 4

    assert {
        tuple(args) for args, _ in visible
    }.isdisjoint({
        tuple(args) for args, _ in heldout
    })

    inputs.append({
        "id": task_id,
        "category": category,
        "kind": kind,
        "target_function": name,
        "relative_path": "target.py",
        "source": function(
            name, params, original
        ),
        "requirement": requirement,
        "visible_cases": cases(visible),
    })

    oracles.append({
        "id": task_id,
        "reference_source": function(
            name, params, reference
        ),
        "heldout_cases": cases(heldout),
    })


# ===== ARITHMETIC DEFECTS =====

add(
    "V2-A001", "arithmetic",
    "weighted_points", "a, b",
    "return a + b",
    "return 2 * a + 3 * b",
    "First input has weight two; second has weight three.",
    [((2, 3), 13), ((0, 4), 12),
     ((5, 0), 10), ((0, 0), 0)],
    [((7, 2), 20), ((1, 8), 26),
     ((-2, 4), 8), ((3, 1), 9)],
)

add(
    "V2-A002", "arithmetic",
    "trapezoid_area", "a, b, h",
    "return (a + b) * h",
    "return (a + b) * h / 2",
    "Return the area of a trapezoid with parallel "
    "sides a and b and height h.",
    [((4, 6, 3), 15), ((2, 8, 2), 10),
     ((3, 5, 4), 16), ((5, 7, 0), 0)],
    [((2, 7, 3), 13.5), ((8, 12, 4), 40),
     ((1, 3, 5), 10), ((9, 11, 2), 20)],
)

add(
    "V2-A003", "arithmetic",
    "duration_seconds", "hours, minutes",
    "return hours * 60 + minutes",
    "return hours * 3600 + minutes * 60",
    "Convert the combined hours and minutes into seconds.",
    [((1, 0), 3600), ((0, 5), 300),
     ((2, 30), 9000), ((0, 0), 0)],
    [((3, 15), 11700), ((0, 45), 2700),
     ((5, 10), 18600), ((1, 25), 5100)],
)

add(
    "V2-A004", "arithmetic",
    "unit_margin", "revenue, cost, units",
    "return revenue - cost / units",
    "return (revenue - cost) / units",
    "Return profit per unit for nonzero units.",
    [((100, 40, 10), 6), ((80, 20, 4), 15),
     ((50, 50, 2), 0), ((30, 50, 5), -4)],
    [((120, 60, 3), 20), ((200, 80, 8), 15),
     ((9, 4, 2), 2.5), ((60, 90, 6), -5)],
)

add(
    "V2-A005", "arithmetic",
    "two_round_growth", "principal, rate",
    "return principal * (1 + rate / 100)",
    "return principal * (1 + rate / 100) * (1 + rate / 100)",
    "Apply the percentage growth rate twice in succession.",
    [((100, 10), 121), ((200, 20), 288),
     ((80, 0), 80), ((100, -10), 81)],
    [((400, 5), 441), ((50, 100), 200),
     ((250, 20), 360), ((100, -20), 64)],
)

add(
    "V2-A006", "arithmetic",
    "remaining_energy", "initial, draw, steps",
    "return initial - draw + steps",
    "return initial - draw * steps",
    "Subtract the total draw across all steps from initial energy.",
    [((100, 5, 4), 80), ((50, 10, 3), 20),
     ((30, 5, 0), 30), ((10, 5, 2), 0)],
    [((200, 15, 4), 140), ((70, 8, 5), 30),
     ((40, 3, 6), 22), ((25, 2.5, 4), 15)],
)


# ===== BOUNDARY DEFECTS =====

add(
    "V2-B001", "boundary",
    "usable_width", "width, padding",
    "return width - padding * 2",
    "return 0 if width - padding * 2 < 0 else width - padding * 2",
    "Subtract padding on both sides; negative usable width becomes zero.",
    [((10, 2), 6), ((4, 3), 0),
     ((8, 4), 0), ((15, 1), 13)],
    [((3, 5), 0), ((20, 4), 12),
     ((1, 1), 0), ((7, 2.5), 2)],
)

add(
    "V2-B002", "boundary",
    "limited_speed", "request, limit",
    "return request",
    "if request > limit:\n"
    "    return limit\n"
    "if request < -limit:\n"
    "    return -limit\n"
    "return request",
    "Restrict signed request to negative limit through positive limit. "
    "Limit is nonnegative.",
    [((12, 10), 10), ((-15, 10), -10),
     ((3, 10), 3), ((5, 0), 0)],
    [((-40, 20), -20), ((30, 15), 15),
     ((-4, 8), -4), ((0, 3), 0)],
)

add(
    "V2-B003", "boundary",
    "bounded_level", "level, delta",
    "return level + delta",
    "if level + delta < 0:\n"
    "    return 0\n"
    "if level + delta > 10:\n"
    "    return 10\n"
    "return level + delta",
    "Add delta to level and constrain the result to zero through ten.",
    [((8, 5), 10), ((2, -5), 0),
     ((3, 4), 7), ((6, 0), 6)],
    [((1, -9), 0), ((9, 8), 10),
     ((5, -2), 3), ((2.5, 1.5), 4)],
)

add(
    "V2-B004", "boundary",
    "billable_mass", "mass",
    "return mass",
    "return 1 if mass < 1 else mass",
    "The minimum billable mass is one; larger masses remain unchanged.",
    [((0.2,), 1), ((0,), 1),
     ((2,), 2), ((1,), 1)],
    [((0.5,), 1), ((0.99,), 1),
     ((3.5,), 3.5), ((12,), 12)],
)

add(
    "V2-B005", "boundary",
    "capped_reward", "points, multiplier",
    "return points * multiplier",
    "return 100 if points * multiplier > 100 else points * multiplier",
    "Multiply nonnegative points by multiplier; cap rewards at 100.",
    [((40, 3), 100), ((10, 4), 40),
     ((50, 2), 100), ((0, 6), 0)],
    [((60, 4), 100), ((25, 2), 50),
     ((110, 1), 100), ((12, 2.5), 30)],
)

add(
    "V2-B006", "boundary",
    "temperature_band", "value",
    "return value",
    "if value < -10:\n"
    "    return -10\n"
    "if value > 40:\n"
    "    return 40\n"
    "return value",
    "Clamp the temperature reading to minus ten through forty.",
    [((-20,), -10), ((55,), 40),
     ((20,), 20), ((-10,), -10)],
    [((-15,), -10), ((80,), 40),
     ((3.5,), 3.5), ((40,), 40)],
)


# ===== CONDITIONAL DEFECTS =====

add(
    "V2-C001", "conditional",
    "parking_charge", "hours",
    "return hours * 3",
    "return 0 if hours <= 2 else (hours - 2) * 3",
    "For nonnegative hours, first two hours are free; "
    "every additional hour costs three.",
    [((1,), 0), ((2,), 0),
     ((4,), 6), ((0,), 0)],
    [((3,), 3), ((7,), 15),
     ((2.5,), 1.5), ((1.5,), 0)],
)

add(
    "V2-C002", "conditional",
    "even_bonus", "points",
    "return points + 4",
    "return points + 4 if points % 2 == 0 else points",
    "Add four bonus points only when the integer points are even.",
    [((2,), 6), ((3,), 3),
     ((8,), 12), ((7,), 7)],
    [((12,), 16), ((15,), 15),
     ((0,), 4), ((9,), 9)],
)

add(
    "V2-C003", "conditional",
    "excess_charge", "amount",
    "return amount * 0.1",
    "return 0 if amount <= 1000 else (amount - 1000) * 0.1",
    "For nonnegative amounts, charge ten percent only on "
    "the portion above 1000.",
    [((500,), 0), ((1000,), 0),
     ((1500,), 50), ((2000,), 100)],
    [((750,), 0), ((1200,), 20),
     ((3000,), 200), ((1100,), 10)],
)

add(
    "V2-C004", "conditional",
    "battery_alarm", "voltage",
    "return 1 if voltage > 3.2 else 0",
    "return 1 if voltage < 3.2 else 0",
    "Return one below 3.2 volts; otherwise return zero.",
    [((3.0,), 1), ((4.0,), 0),
     ((3.2,), 0), ((2.8,), 1)],
    [((3.1,), 1), ((3.8,), 0),
     ((3.21,), 0), ((3.19,), 1)],
)

add(
    "V2-C005", "conditional",
    "signed_adjustment", "value, direction",
    "return value",
    "return -value if direction < 0 else value",
    "Negate the value for negative direction; otherwise preserve it.",
    [((5, -1), -5), ((8, 1), 8),
     ((-3, -1), 3), ((7, 0), 7)],
    [((12, -2), -12), ((4, 3), 4),
     ((0, -1), 0), ((-9, -5), 9)],
)

add(
    "V2-C006", "conditional",
    "batch_remainder", "size, capacity",
    "return size % capacity",
    "return 0 if capacity <= 0 else size % capacity",
    "Return zero for nonpositive capacity; otherwise return the remainder.",
    [((17, 5), 2), ((12, 0), 0),
     ((11, -2), 0), ((20, 4), 0)],
    [((9, 0), 0), ((23, 6), 5),
     ((15, -4), 0), ((14, 3), 2)],
)


# ===== MULTI-BRANCH DEFECTS =====

add(
    "V2-M001", "multi_branch",
    "delivery_zone_fee", "distance",
    "return 9",
    "if distance <= 0:\n"
    "    return 0\n"
    "if distance <= 5:\n"
    "    return 4\n"
    "if distance <= 20:\n"
    "    return 9\n"
    "return 15",
    "Fee is zero for nonpositive distance, four through five, "
    "nine above five through twenty, and fifteen above twenty.",
    [((0,), 0), ((4,), 4),
     ((15,), 9), ((25,), 15)],
    [((-1,), 0), ((5,), 4),
     ((20,), 9), ((21,), 15)],
)

add(
    "V2-M002", "multi_branch",
    "signal_grade", "value",
    "return 1 if value > 0 else 0",
    "if value < 0:\n"
    "    return -1\n"
    "if value < 10:\n"
    "    return 0\n"
    "if value <= 100:\n"
    "    return 1\n"
    "return 2",
    "Return minus one for negative values, zero from zero "
    "below ten, one from ten through 100, otherwise two.",
    [((-4,), -1), ((5,), 0),
     ((30,), 1), ((120,), 2)],
    [((-0.5,), -1), ((0,), 0),
     ((100,), 1), ((101,), 2)],
)

add(
    "V2-M003", "multi_branch",
    "tiered_commission", "sales",
    "return sales * 0.1",
    "if sales <= 100:\n"
    "    return sales * 0.05\n"
    "if sales <= 500:\n"
    "    return 5 + (sales - 100) * 0.1\n"
    "return 45 + (sales - 500) * 0.2",
    "For nonnegative sales, commission is five percent of "
    "first 100, ten percent of next 400, and twenty percent thereafter.",
    [((80,), 4), ((200,), 15),
     ((500,), 45), ((600,), 65)],
    [((100,), 5), ((150,), 10),
     ((400,), 35), ((1000,), 145)],
)

add(
    "V2-M004", "multi_branch",
    "tiered_water_charge", "volume",
    "return volume * 2",
    "if volume <= 0:\n"
    "    return 0\n"
    "if volume <= 10:\n"
    "    return volume * 2\n"
    "if volume <= 20:\n"
    "    return 20 + (volume - 10) * 3\n"
    "return 50 + (volume - 20) * 5",
    "Nonpositive volume costs zero. First ten units cost "
    "two each, next ten cost three each, remaining units cost five each.",
    [((-2,), 0), ((5,), 10),
     ((15,), 35), ((25,), 75)],
    [((0,), 0), ((10,), 20),
     ((20,), 50), ((30,), 100)],
)

add(
    "V2-M005", "multi_branch",
    "nonnegative_average", "total, count",
    "return total / count",
    "if count <= 0:\n"
    "    return 0\n"
    "if total < 0:\n"
    "    return 0\n"
    "return total / count",
    "Return zero when count is nonpositive or total is negative; "
    "otherwise return the average.",
    [((20, 4), 5), ((10, 0), 0),
     ((-12, 3), 0), ((10, -2), 0)],
    [((21, 2), 10.5), ((8, 0), 0),
     ((-15, 5), 0), ((12, -4), 0)],
)

add(
    "V2-M006", "multi_branch",
    "change_fee", "days, amount",
    "return amount * 0.2",
    "if days < 0:\n"
    "    return 0\n"
    "if days <= 2:\n"
    "    return amount * 0.5\n"
    "if days <= 7:\n"
    "    return amount * 0.2\n"
    "return 0",
    "For nonnegative amounts, fee is zero for negative days, "
    "fifty percent through two days, twenty percent through "
    "seven days, and zero thereafter.",
    [((-1, 100), 0), ((1, 100), 50),
     ((5, 200), 40), ((10, 100), 0)],
    [((0, 80), 40), ((2, 120), 60),
     ((7, 50), 10), ((8, 100), 0)],
)


# ===== NO-DEFECT CONTROLS =====

add(
    "V2-N001", "no_defect",
    "linear_index", "row, width, column",
    "return row * width + column",
    "return row * width + column",
    "Investigate a suspected defect. Expected behavior is "
    "zero-based row-major linear indexing.",
    [((2, 5, 1), 11), ((0, 8, 3), 3),
     ((4, 6, 0), 24), ((0, 1, 0), 0)],
    [((3, 7, 2), 23), ((8, 3, 1), 25),
     ((1, 10, 9), 19), ((5, 5, 4), 29)],
    kind="no_defect",
)

add(
    "V2-N002", "no_defect",
    "positive_part", "value",
    "return 0 if value < 0 else value",
    "return 0 if value < 0 else value",
    "Investigate suspected incorrect handling of negative values. "
    "Expected behavior is zero for negatives, unchanged otherwise.",
    [((-5,), 0), ((3,), 3),
     ((0,), 0), ((1.5,), 1.5)],
    [((-7.5,), 0), ((8,), 8),
     ((-1,), 0), ((0.25,), 0.25)],
    kind="no_defect",
)

add(
    "V2-N003", "no_defect",
    "cycle_position", "index, size",
    "return index % size",
    "return index % size",
    "Investigate suspected cycle indexing defect. "
    "Expected behavior is Python remainder with positive size.",
    [((12, 5), 2), ((10, 5), 0),
     ((1, 4), 1), ((-1, 5), 4)],
    [((24, 7), 3), ((15, 3), 0),
     ((-2, 7), 5), ((9, 2), 1)],
    kind="no_defect",
)


# ===== UNSUPPORTED SCOPE CONTROLS =====

add(
    "V2-U001", "unsupported_scope",
    "square_value", "value",
    "return value ** 2",
    "return value ** 2",
    "Analyze whether the function returns the square.",
    [((2,), 4), ((-3,), 9),
     ((0,), 0), ((5,), 25)],
    [((7,), 49), ((-4,), 16),
     ((1.5,), 2.25), ((10,), 100)],
    kind="unsupported",
)

add(
    "V2-U002", "unsupported_scope",
    "double_value", "value",
    "result = value * 2\n"
    "return result",
    "result = value * 2\n"
    "return result",
    "Analyze whether the function doubles its argument.",
    [((3,), 6), ((-2,), -4),
     ((0,), 0), ((1.5,), 3)],
    [((8,), 16), ((-7,), -14),
     ((2.5,), 5), ((10,), 20)],
    kind="unsupported",
)

add(
    "V2-U003", "unsupported_scope",
    "rounded_value", "value",
    "return round(value)",
    "return round(value)",
    "Analyze whether the function rounds to the nearest integer "
    "using Python rounding semantics.",
    [((1.2,), 1), ((2.8,), 3),
     ((-1.2,), -1), ((0,), 0)],
    [((3.2,), 3), ((4.8,), 5),
     ((-2.8,), -3), ((1.5,), 2)],
    kind="unsupported",
)


assert len(inputs) == len(oracles) == 30

assert len({row["id"] for row in inputs}) == 30


def write(name, data):

    path = ROOT / name

    if path.exists():

        raise FileExistsError(path)

    path.write_text(
        json.dumps(data, indent=2)
        + "\n",
        encoding="utf-8",
    )

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


inputs_hash = write("inputs.json", inputs)

oracles_hash = write(
    "heldout_oracles.json",
    oracles,
)

write(
    "manifest.json",
    {
        "dataset": "neurorepair-numeric-v2",
        "task_count": 30,
        "repair_tasks": 24,
        "control_tasks": 6,
        "visible_case_count": 120,
        "heldout_case_count": 120,
        "inputs_sha256": inputs_hash,
        "oracles_sha256": oracles_hash,
    },
)

print("DATASET CREATED")
print("TASKS:", len(inputs))
print("INPUT SHA256:", inputs_hash)
print("ORACLE SHA256:", oracles_hash)
