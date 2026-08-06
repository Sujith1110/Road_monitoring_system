class ADASDecisionEngine:

    def __init__(self):

        self.state = "NORMAL"

    def evaluate(
        self,
        driver_state,
        phone_state,
        fcw_state,
        lane_state
    ):

        decision = {
            "state": "NORMAL",
            "level": 0,
            "message": "All systems normal"
        }

        # ---------------------------------
        # Highest Priority
        # ---------------------------------

        if fcw_state == "EMERGENCY":

            decision["state"] = "EMERGENCY"
            decision["level"] = 3
            decision["message"] = "Immediate Collision Risk"

            return decision

        if driver_state == "SLEEPING":

            decision["state"] = "EMERGENCY"
            decision["level"] = 3
            decision["message"] = "Driver Sleeping"

            return decision

        # ---------------------------------
        # Warning
        # ---------------------------------

        if (
            fcw_state == "WARNING"
            or lane_state == "DEPARTURE"
            or phone_state == "PHONE_USAGE"
        ):

            decision["state"] = "WARNING"
            decision["level"] = 2
            decision["message"] = "Driver Attention Required"

            return decision

        # ---------------------------------
        # Caution
        # ---------------------------------

        if (
            driver_state == "DROWSY"
            or lane_state == "WARNING"
        ):

            decision["state"] = "CAUTION"
            decision["level"] = 1
            decision["message"] = "Drive Carefully"

            return decision

        return decision