"""Shared field names and label constants."""

INPUT_FIELDS = [
    "Malfunction",
    "vehicle hazard",
    "Manoeuvre",
    "Road Layout",
    "Weather",
    "Visibility",
    "Nearby elements",
    "Driver in car or not",
    "ego vehicle speed",
    "other vehicle speed",
    "relative position",
]

OUTPUT_FIELDS = [
    "hazardous event",
    "Possible Hazard",
    "Persons at risk",
    "Exposure or Frequency 'E'",
    "Severity 'S'",
    "Control ability 'C'",
    "Resulting A SIL",
    "Safety Goal",
    "FTTI",
]

RISK_FIELDS = [
    "Exposure or Frequency 'E'",
    "Severity 'S'",
    "Control ability 'C'",
    "Resulting A SIL",
    "FTTI",
]

E_FIELD = "Exposure or Frequency 'E'"
S_FIELD = "Severity 'S'"
C_FIELD = "Control ability 'C'"
ASIL_FIELD = "Resulting A SIL"

HAZARD_REAR_END = "非预期驱动，我车追尾前车"
HAZARD_SIDE = "非预期驱动，本车侧撞"

PERSONS_WEAK = "本车人员和行人。"
PERSONS_VEHICLE = "本车人员和前车人员。"

SAFETY_GOAL = "应避免车辆非预期产生驱动力"
NO_VALUE = "/"

