class LaneDepartureEngine:

    def __init__(self):

        # Thresholds in meters
        self.safe_limit = 0.30
        self.warning_limit = 0.60

    def evaluate(self, offset_data, curvature_data):

        state = "UNKNOWN"
        level = 0
        message = "Lane status unavailable"

        offset = offset_data["offset_meters"]

        # Cannot evaluate if offset is unavailable
        if offset is None:
            return {
                "state": state,
                "level": level,
                "message": message
            }

        direction = offset_data["direction"]
        road = curvature_data["road_direction"]

        if offset < self.safe_limit:

            state = "SAFE"
            level = 0
            message = "Vehicle centered in lane"

        elif offset < self.warning_limit:

            state = "WARNING"
            level = 1
            message = f"Drifting {direction}"

        else:

            state = "DEPARTURE"
            level = 2
            message = f"Lane Departure ({direction})"

        return {
            "state": state,
            "level": level,
            "message": message,
            "road": road
        }