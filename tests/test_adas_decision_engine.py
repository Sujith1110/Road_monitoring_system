from modules.adas_decision_engine import ADASDecisionEngine

adas = ADASDecisionEngine()

tests = [

    ("NORMAL", "NO_PHONE", "SAFE", "SAFE"),

    ("DROWSY", "NO_PHONE", "SAFE", "SAFE"),

    ("NORMAL", "PHONE_USAGE", "SAFE", "SAFE"),

    ("NORMAL", "NO_PHONE", "WARNING", "SAFE"),

    ("SLEEPING", "PHONE_USAGE", "EMERGENCY", "DEPARTURE"),
]

for driver, phone, fcw, lane in tests:

    result = adas.evaluate(
        driver,
        phone,
        fcw,
        lane
    )

    print("--------------------------------")
    print("Driver :", driver)
    print("Phone  :", phone)
    print("FCW    :", fcw)
    print("Lane   :", lane)
    print("ADAS   :", result["state"])
    print("Level  :", result["level"])
    print("Msg    :", result["message"])