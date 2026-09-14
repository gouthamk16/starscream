from dummy_policy.px4_topics import versioned_fmu_topic


def test_appends_version_suffix_when_message_is_versioned():
    assert versioned_fmu_topic('/fmu/out/vehicle_status', 4) == '/fmu/out/vehicle_status_v4'


def test_keeps_unversioned_topic_name():
    assert versioned_fmu_topic('/fmu/in/vehicle_command', 0) == '/fmu/in/vehicle_command'
