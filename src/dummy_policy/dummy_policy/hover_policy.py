from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleState:
    heard: bool = False
    armed: bool = False
    offboard: bool = False


@dataclass(frozen=True)
class TickResult:
    position: tuple[float, float, float]
    engage_offboard: bool
    arm: bool


class HoverPolicy:
    """PX4 offboard needs setpoints streaming before it will accept the mode switch."""

    def __init__(self, hover_z_ned: float = -2.0, stream_before_offboard: int = 10) -> None:
        self._hover_z_ned = hover_z_ned
        self._stream_before_offboard = stream_before_offboard
        self._streamed = 0

    def tick(self, vehicle: VehicleState) -> TickResult:
        switch = False
        if vehicle.heard:
            if self._streamed < self._stream_before_offboard:
                self._streamed += 1
            else:
                switch = not (vehicle.armed and vehicle.offboard)
        return TickResult(
            position=(0.0, 0.0, self._hover_z_ned),
            engage_offboard=switch,
            arm=switch,
        )
