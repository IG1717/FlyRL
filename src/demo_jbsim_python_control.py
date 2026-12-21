import jsbsim
import time
from pathlib import Path

FLIGHTGEAR_CONFIG = Path(__file__).resolve().parent.parent / "config" / "flightgear.xml"

fdm = jsbsim.FGFDMExec(None)  # Use JSBSim default aircraft data.
fdm.set_debug_level(0)        # quiet JSBSim's own printing
fdm.set_output_directive(str(FLIGHTGEAR_CONFIG))
fdm.load_model('c172x')

fdm["ic/lat-geod-deg"] = 29.76      # Houston, scenery already loaded
fdm["ic/long-gc-deg"] = -95.16
fdm["ic/h-sl-ft"] = 3000            # altitude
fdm["ic/vc-kts"] = 100              # airspeed
fdm["ic/psi-true-deg"] = 90         # heading east

fdm.run_ic()

print("Start position:", fdm["position/lat-geod-deg"], fdm["position/long-gc-deg"])

fdm["propulsion/set-running"] = -1
fdm["fcs/mixture-cmd-norm"] = 1.0
fdm["fcs/throttle-cmd-norm"] = 0.8

dt = fdm.get_delta_t()
while fdm["simulation/sim-time-sec"] < 60:
    t = fdm["simulation/sim-time-sec"]

    if t < 10:
        fdm["fcs/aileron-cmd-norm"] = 0.0
    else:
        fdm["fcs/aileron-cmd-norm"] = 0.1

    fdm.run()
    time.sleep(dt)