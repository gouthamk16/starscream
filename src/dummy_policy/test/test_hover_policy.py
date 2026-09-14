from dummy_policy.hover_policy import HoverPolicy, VehicleState


def test_does_not_arm_until_px4_is_heard():
    policy = HoverPolicy(hover_z_ned=-2.0, stream_before_offboard=2)
    silent = VehicleState()

    for _ in range(20):
        result = policy.tick(silent)
        assert result.engage_offboard is False
        assert result.arm is False
        assert result.position == (0.0, 0.0, -2.0)


def test_streams_setpoints_before_arming_once_px4_is_heard():
    policy = HoverPolicy(hover_z_ned=-2.0, stream_before_offboard=10)
    heard = VehicleState(heard=True)

    for _ in range(10):
        result = policy.tick(heard)
        assert result.engage_offboard is False
        assert result.arm is False
        assert result.position == (0.0, 0.0, -2.0)

    result = policy.tick(heard)
    assert result.engage_offboard is True
    assert result.arm is True


def test_retries_arm_until_vehicle_is_armed_in_offboard():
    policy = HoverPolicy(hover_z_ned=-2.0, stream_before_offboard=1)
    heard = VehicleState(heard=True)
    policy.tick(heard)

    for _ in range(5):
        result = policy.tick(heard)
        assert result.engage_offboard is True
        assert result.arm is True

    flying = VehicleState(heard=True, armed=True, offboard=True)
    result = policy.tick(flying)
    assert result.engage_offboard is False
    assert result.arm is False
    assert result.position == (0.0, 0.0, -2.0)
