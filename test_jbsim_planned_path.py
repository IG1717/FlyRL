import jsbsim
import time

fdm = jsbsim.FGFDMExec(None)  # Use JSBSim default aircraft data.
fdm.set_debug_level(0)        # quiet JSBSim's own printing
fdm.set_output_directive("/Users/ilangoldfein/dev/FlyRL/flightgear.xml")
fdm.load_script('scripts/c1723.xml')
fdm.run_ic()

print("Start position:", fdm["position/lat-geod-deg"], fdm["position/long-gc-deg"])

dt = fdm.get_delta_t()
while fdm.run():
  time.sleep(dt)