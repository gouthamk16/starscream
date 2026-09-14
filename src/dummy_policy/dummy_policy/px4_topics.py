def versioned_fmu_topic(base: str, message_version: int) -> str:
    """PX4 appends _vN to DDS topic names when the uORB message has MESSAGE_VERSION > 0."""
    if message_version:
        return f'{base}_v{message_version}'
    return base
