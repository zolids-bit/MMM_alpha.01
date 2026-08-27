"""Canonical channel-family labels for Meridian InputData coordinates."""

from __future__ import annotations


CHANNEL_FAMILIES = (
    ("media_channel", "Paid Media"),
    ("rf_channel", "Paid RF"),
    ("organic_media_channel", "Organic Media"),
    ("organic_rf_channel", "Organic RF"),
    ("non_media_channel", "Non-Media"),
)


def coordinate_values(input_data, coordinate: str) -> list[str]:
    """Return string coordinate values, or an empty list when absent."""
    values = getattr(input_data, coordinate, None)
    if values is None:
        return []
    return [str(value) for value in values.values]


def channel_type_by_name(input_data) -> dict[str, str]:
    """Map every configured Meridian channel name to its treatment family."""
    return {
        channel: family
        for coordinate, family in CHANNEL_FAMILIES
        for channel in coordinate_values(input_data, coordinate)
    }
