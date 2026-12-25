import numpy as np

TELEMETRY_DTYPE = np.dtype(
    [
        ("timestamp_us", "<i8"),
        ("acceleration_x_raw", "<i2"),
        ("acceleration_y_raw", "<i2"),
        ("acceleration_z_raw", "<i2"),
        ("pressure_pa", "<u4"),
        ("temperature_centi_c", "<i2"),
        ("status", "u1"),
    ],
)
START_TIMESTAMP_US = 1_766_620_800_000_000
SAMPLE_INTERVAL_US = 5_000


def generate_telemetry_records(record_count: int, seed: int = 0) -> np.ndarray:
    random_generator = np.random.default_rng(seed)
    time_s = np.arange(record_count) * SAMPLE_INTERVAL_US / 1_000_000

    def add_noise(signal: np.ndarray, standard_deviation: float) -> np.ndarray:
        noise = random_generator.normal(0, standard_deviation, record_count)
        return np.rint(signal + noise)

    records = np.empty(record_count, dtype=TELEMETRY_DTYPE)
    intervals_us = add_noise(np.full(record_count, SAMPLE_INTERVAL_US), 3)
    records["timestamp_us"] = START_TIMESTAMP_US + np.cumsum(intervals_us)
    records["acceleration_x_raw"] = add_noise(3000 * np.sin(0.5 * time_s), 8)
    records["acceleration_y_raw"] = add_noise(3000 * np.sin(0.8 * time_s), 8)
    records["acceleration_z_raw"] = add_noise(3000 * np.sin(1.1 * time_s), 8)
    records["pressure_pa"] = add_noise(80_000 + 20_000 * np.cos(time_s / 1000), 3)
    records["temperature_centi_c"] = add_noise(2200 + 300 * np.sin(time_s / 600), 1)
    records["status"] = random_generator.random(record_count) < 0.0001
    return records
