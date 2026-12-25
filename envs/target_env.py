import numpy as np
import gymnasium as gym

from envs.flight_env import FlightEnv

FT_TO_M = 0.3048
M_PER_DEG_LAT = 111_320  # meters in one degree of latitude


class TargetEnv(FlightEnv):
    """Fly an F-16 from a random start to a random target point."""

    def __init__(self, _render=False):
        super().__init__(_render)
        self.plane = "f16"
        self.max_time = 120
        self.arrive_distance = 300  # meters

        # FlightEnv's observations + 4 for the target: sin and cos of its direction,
        # horizontal distance, and height difference
        parent_size = self.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(parent_size + 4,), dtype=np.float32
        )

    def _set_start(self):
        rng = self.np_random
        lat, lon = 29.76, -95.16
        altitude = rng.uniform(8000, 15000)

        self.fdm["ic/lat-geod-deg"] = lat
        self.fdm["ic/long-gc-deg"] = lon
        self.fdm["ic/h-sl-ft"] = altitude
        self.fdm["ic/vc-kts"] = rng.uniform(300, 400)
        self.fdm["ic/psi-true-deg"] = rng.uniform(0, 360)
        self.fdm["ic/phi-deg"] = rng.uniform(-30, 30)
        self.fdm["ic/theta-deg"] = rng.uniform(-10, 10)

        # Random target, 4 to 10 km away in any direction (meters converted to degrees)
        distance = rng.uniform(4000, 10000)
        direction = rng.uniform(0, 2 * np.pi)
        self.target_lat = lat + distance * np.cos(direction) / M_PER_DEG_LAT
        self.target_lon = lon + distance * np.sin(direction) / (M_PER_DEG_LAT * np.cos(np.radians(lat)))
        self.target_alt = altitude + rng.uniform(-2000, 2000)

    def _to_target(self):
        """Meters north, east and up from the plane to the target."""
        lat = self.fdm["position/lat-geod-deg"]
        north = (self.target_lat - lat) * M_PER_DEG_LAT
        east = (self.target_lon - self.fdm["position/long-gc-deg"]) * M_PER_DEG_LAT * np.cos(np.radians(lat))
        up = (self.target_alt - self.fdm["position/h-sl-ft"]) * FT_TO_M
        return north, east, up

    def _distance(self):
        return float(np.linalg.norm(self._to_target()))

    def _get_obs(self):
        north, east, up = self._to_target()
        # Direction to the target relative to the nose: 0 = straight ahead
        bearing = np.arctan2(east, north) - self.fdm["attitude/psi-rad"]
        target = [np.sin(bearing), np.cos(bearing), np.hypot(north, east), up]
        return np.concatenate([super()._get_obs(), np.array(target, dtype=np.float32)])

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.last_distance = self._distance()
        return obs, info

    def _is_success(self):
        return self._distance() < self.arrive_distance

    def _get_reward(self, crashed, success):
        """1 point per 100 m closer to the target, +10 for arriving, -10 for crashing."""
        distance = self._distance()
        progress = self.last_distance - distance
        self.last_distance = distance

        if crashed:
            return -10.0
        if success:
            return 10.0
        return float(progress / 100)
