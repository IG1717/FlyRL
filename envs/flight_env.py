import numpy as np
import gymnasium as gym
import jsbsim
import time
from pathlib import Path

FLIGHTGEAR_CONFIG = Path(__file__).resolve().parent.parent / "config" / "flightgear.xml"

class FlightEnv(gym.Env):
    def __init__(self, _render=False):
        super().__init__()
        self.render_fg = _render
        self.steps_per_action = 10 # Steps to take after each agent action
        self.max_time = 60 # Amount of time in sections that simulation can run for
        self.plane = "c172x"
        
        
        # All controls
        self.controls = [
            "fcs/aileron-cmd-norm",
            "fcs/elevator-cmd-norm",
            "fcs/rudder-cmd-norm",
            "fcs/throttle-cmd-norm",
        ]
        
        # All sensors
        self.sensors = [
            # Attitude (2) - heading is added as sin/cos in _get_obs
            "attitude/phi-rad",          # 0: Roll
            "attitude/theta-rad",        # 1: Pitch
            # Angular Rates (3)
            "velocities/p-rad_sec",      # 2: Roll rate
            "velocities/q-rad_sec",      # 3: Pitch rate
            "velocities/r-rad_sec",      # 4: Yaw rate
            # Air Data & Position (5)
            "velocities/vc-kts",         # 5: Calibrated airspeed
            "position/h-sl-ft",          # 6: Altitude ASL
            "velocities/h-dot-fps",      # 7: Climb/sink rate
            "aero/alpha-rad",            # 8: Angle of attack
            "aero/beta-rad",             # 9: Sideslip angle
            # Load Factor (1)
            "accelerations/Nz",          # 10: Vertical G-load
            # Actuator Feedback (4)
            "fcs/left-aileron-pos-rad",  # 11: Actual aileron deflection (rad)
            "fcs/elevator-pos-rad",      # 12: Actual elevator deflection (rad)
            "fcs/rudder-pos-rad",        # 13: Actual rudder deflection (rad)
            "fcs/throttle-pos-norm",     # 14: Actual throttle position
        ]
        # Observation indices 15 and 16 are sin(heading) and cos(heading), added in _get_obs
        
        
        self.action_space = gym.spaces.Box(
            # [Aileron, Elevator, Rudder, throttle]
            low=np.array([-1.0, -1.0, -1.0, 0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        
        # Unnormalized observation space 
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self.sensors) + 2,), dtype=np.float32
        )
    
    def _get_obs(self):
        # All values except heading
        values = [self.fdm[sensor] for sensor in self.sensors] 
        # Gets the heading value and takes the sin and cos and adds to final array
        psi = self.fdm["attitude/psi-rad"]
        return np.array(values + [np.sin(psi), np.cos(psi)], dtype=np.float32) 
    
    def _get_reward(self, crashed, success):
        """Reward for holding 3000 ft, heading east, wings level. Max 1.0 per step."""
        if crashed:
            return -10.0

        # Errors from the target
        alt_error = self.fdm["position/h-sl-ft"] - 3000
        heading_error = self.fdm["attitude/psi-rad"] - np.pi / 2  # east
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))  # wrap to [-pi, pi]
        roll = self.fdm["attitude/phi-rad"]

        # Each score is 1 when perfect and falls toward 0
        alt_score = np.exp(-(alt_error / 200) ** 2)
        heading_score = np.exp(-(heading_error / 0.5) ** 2)
        roll_score = np.exp(-(roll / 0.5) ** 2)

        return float(0.5 * alt_score + 0.25 * heading_score + 0.25 * roll_score)
    
    def _is_crashed(self):
        return bool(self.fdm["position/h-sl-ft"] < 500)
    
    def _is_success(self):
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.fdm = jsbsim.FGFDMExec(None)
        self.fdm.set_debug_level(0)
        if self.render_fg:
            self.fdm.set_output_directive(str(FLIGHTGEAR_CONFIG))
        self.fdm.load_model(self.plane)

        # Starting conditions
        self._set_start()
        self.fdm.run_ic()

        # Engine on
        self.fdm["propulsion/set-running"] = -1
        self.fdm["fcs/mixture-cmd-norm"] = 1.0
        
        info = {}

        return self._get_obs(), info
    
    def _set_start(self):
        self.fdm["ic/lat-geod-deg"] = 29.76
        self.fdm["ic/long-gc-deg"] = -95.16
        self.fdm["ic/h-sl-ft"] = 3000
        self.fdm["ic/vc-kts"] = 100
        self.fdm["ic/psi-true-deg"] = 90
        
    def step(self, action):
        if not np.size(action) == len(self.controls):
            raise ValueError("Inputted action has incorrect dimensions")
        
        # Apply the agent's controls
        for control, value in zip(self.controls, action):
            self.fdm[control] = float(value)

        # Run the physics forward
        for _ in range(self.steps_per_action):
            self.fdm.run()
            if self.render_fg:
                time.sleep(self.fdm.get_delta_t())

        obs = self._get_obs()
        crashed = self._is_crashed()
        success = self._is_success()
        terminated = (crashed or success)
        reward = self._get_reward(crashed, success)
        truncated = bool(self.fdm["simulation/sim-time-sec"] > self.max_time)
        info = {"crashed": crashed, "is_success": success}
        return obs, reward, terminated, truncated, info