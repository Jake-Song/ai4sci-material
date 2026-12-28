"""Limit what the recovery CLI sees without modifying the simulator or its log."""


def blind_state(state):
    # Action labels/costs are required to interpret the choices and reserve verification.
    # Keep the same measured history, including the healthy T80 calibration.
    return {key: state[key] for key in (
        "budget", "spent", "remaining", "history", "actions", "labels", "costs", "film"
    )}
